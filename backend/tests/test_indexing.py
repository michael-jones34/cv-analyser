import json
from pathlib import Path

from app.config import Settings
from app.indexing import (
    _FINGERPRINT_KEY,
    _compute_indexing_fingerprint,
    _hash_file_path,
    compute_file_hash,
    run_indexing,
)
from app.vector_store import get_collection

# Stable document IDs used throughout these tests, matching the file layout
# produced by _write_docs().
CV_DOC_ID = "cvs/cv"
JD_DOC_ID = "job_descriptions/job_description"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_docs(
    docs_dir: Path,
    cv_text: str | None = None,
    jd_text: str | None = None,
) -> None:
    """Write one CV and one JD into the expected subdirectory structure."""
    cvs_dir = docs_dir / "cvs"
    jds_dir = docs_dir / "job_descriptions"
    cvs_dir.mkdir(exist_ok=True)
    jds_dir.mkdir(exist_ok=True)
    (cvs_dir / "cv.md").write_text(
        cv_text or "# CV\n\n## Summary\n\nExperienced engineer.",
        encoding="utf-8",
    )
    (jds_dir / "job_description.md").write_text(
        jd_text or "# Job\n\n## Requirements\n\nFive years Python.",
        encoding="utf-8",
    )


def _make_settings(tmp_path: Path) -> tuple[Settings, Path, Path]:
    docs_dir = tmp_path / "documents"
    docs_dir.mkdir()
    chroma_dir = tmp_path / "chroma_db"
    settings = Settings(
        openai_api_key="test-key",
        documents_path=docs_dir,
        chroma_path=chroma_dir,
        chroma_collection_name=f"test_{tmp_path.name}",
    )
    return settings, docs_dir, chroma_dir


# ---------------------------------------------------------------------------
# compute_file_hash
# ---------------------------------------------------------------------------

def test_compute_file_hash_is_deterministic(tmp_path: Path) -> None:
    f = tmp_path / "file.md"
    f.write_text("hello", encoding="utf-8")
    assert compute_file_hash(f) == compute_file_hash(f)


def test_compute_file_hash_changes_with_content(tmp_path: Path) -> None:
    f = tmp_path / "file.md"
    f.write_text("hello", encoding="utf-8")
    h1 = compute_file_hash(f)
    f.write_text("world", encoding="utf-8")
    h2 = compute_file_hash(f)
    assert h1 != h2


# ---------------------------------------------------------------------------
# run_indexing — first run
# ---------------------------------------------------------------------------

def test_new_documents_are_indexed(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)

    status = run_indexing(settings, embed_fn)

    assert status[CV_DOC_ID] == "indexed"
    assert status[JD_DOC_ID] == "indexed"


def test_hash_file_created_after_indexing(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)

    run_indexing(settings, embed_fn)

    assert _hash_file_path(chroma_dir).exists()


def test_stored_hashes_match_files_after_indexing(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)

    run_indexing(settings, embed_fn)

    stored = json.loads(_hash_file_path(chroma_dir).read_text())
    assert stored[CV_DOC_ID] == compute_file_hash(docs_dir / "cvs" / "cv.md")
    assert stored[JD_DOC_ID] == compute_file_hash(docs_dir / "job_descriptions" / "job_description.md")


# ---------------------------------------------------------------------------
# run_indexing — second run, unchanged
# ---------------------------------------------------------------------------

def test_unchanged_documents_are_skipped(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)  # first run

    status = run_indexing(settings, embed_fn)  # second run, nothing changed

    assert status[CV_DOC_ID] == "skipped"
    assert status[JD_DOC_ID] == "skipped"


# ---------------------------------------------------------------------------
# run_indexing — second run, one document changed
# ---------------------------------------------------------------------------

def test_changed_document_is_reindexed(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)

    # Update only cv.md.
    (docs_dir / "cvs" / "cv.md").write_text(
        "# CV\n\n## Summary\n\nUpdated experience.", encoding="utf-8"
    )

    status = run_indexing(settings, embed_fn)

    assert status[CV_DOC_ID] == "indexed"
    assert status[JD_DOC_ID] == "skipped"


def test_reindex_replaces_old_chunks(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir, cv_text="# CV\n\n## Summary\n\nOriginal content.")
    run_indexing(settings, embed_fn)

    # Replace cv.md with content that produces the same number of chunks.
    _write_docs(docs_dir, cv_text="# CV\n\n## Summary\n\nReplaced content.")
    run_indexing(settings, embed_fn)

    collection = get_collection(chroma_dir, settings.chroma_collection_name)
    results = collection.get(where={"document_id": CV_DOC_ID}, include=["documents"])
    assert any("Replaced content" in doc for doc in results["documents"])
    assert not any("Original content" in doc for doc in results["documents"])


def test_hash_updated_for_changed_document(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)

    new_cv_text = "# CV\n\n## Summary\n\nChanged."
    cv_path = docs_dir / "cvs" / "cv.md"
    cv_path.write_text(new_cv_text, encoding="utf-8")
    run_indexing(settings, embed_fn)

    stored = json.loads(_hash_file_path(chroma_dir).read_text())
    assert stored[CV_DOC_ID] == compute_file_hash(cv_path)


# ---------------------------------------------------------------------------
# run_indexing — multiple documents of the same type
# ---------------------------------------------------------------------------

def test_multiple_cvs_all_indexed(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, _ = _make_settings(tmp_path)
    cvs_dir = docs_dir / "cvs"
    jds_dir = docs_dir / "job_descriptions"
    cvs_dir.mkdir()
    jds_dir.mkdir()
    (cvs_dir / "cv_alice.md").write_text("# Alice\n\n## Summary\n\nFrontend engineer.", encoding="utf-8")
    (cvs_dir / "cv_bob.md").write_text("# Bob\n\n## Summary\n\nBackend engineer.", encoding="utf-8")
    (jds_dir / "jd.md").write_text("# Job\n\n## Requirements\n\nPython.", encoding="utf-8")

    status = run_indexing(settings, embed_fn)

    assert status["cvs/cv_alice"] == "indexed"
    assert status["cvs/cv_bob"] == "indexed"
    assert status["job_descriptions/jd"] == "indexed"
    assert len(status) == 3


def test_selective_reindex_one_of_two_cvs(tmp_path: Path, embed_fn) -> None:
    """Changing one of two CVs must re-index only that CV."""
    settings, docs_dir, _ = _make_settings(tmp_path)
    cvs_dir = docs_dir / "cvs"
    jds_dir = docs_dir / "job_descriptions"
    cvs_dir.mkdir()
    jds_dir.mkdir()
    (cvs_dir / "cv_alice.md").write_text("# Alice\n\n## Summary\n\nFrontend.", encoding="utf-8")
    (cvs_dir / "cv_bob.md").write_text("# Bob\n\n## Summary\n\nBackend.", encoding="utf-8")
    (jds_dir / "jd.md").write_text("# Job\n\n## Requirements\n\nPython.", encoding="utf-8")
    run_indexing(settings, embed_fn)

    (cvs_dir / "cv_alice.md").write_text(
        "# Alice\n\n## Summary\n\nFrontend and mobile.", encoding="utf-8"
    )

    status = run_indexing(settings, embed_fn)

    assert status["cvs/cv_alice"] == "indexed"
    assert status["cvs/cv_bob"] == "skipped"
    assert status["job_descriptions/jd"] == "skipped"


# ---------------------------------------------------------------------------
# run_indexing — deleted documents
# ---------------------------------------------------------------------------

def test_deleted_document_removed_from_index(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    cvs_dir = docs_dir / "cvs"
    jds_dir = docs_dir / "job_descriptions"
    cvs_dir.mkdir()
    jds_dir.mkdir()
    alice_path = cvs_dir / "cv_alice.md"
    alice_path.write_text("# Alice\n\n## Summary\n\nFrontend.", encoding="utf-8")
    (cvs_dir / "cv_bob.md").write_text("# Bob\n\n## Summary\n\nBackend.", encoding="utf-8")
    (jds_dir / "jd.md").write_text("# Job\n\n## Requirements\n\nPython.", encoding="utf-8")
    run_indexing(settings, embed_fn)

    # Delete Alice's CV.
    alice_path.unlink()

    status = run_indexing(settings, embed_fn)

    assert status["cvs/cv_alice"] == "deleted"
    assert status["cvs/cv_bob"] == "skipped"

    # Chunks for the deleted document must be gone from Chroma.
    collection = get_collection(chroma_dir, settings.chroma_collection_name)
    remaining = collection.get(include=["metadatas"])
    doc_ids = {m["document_id"] for m in remaining["metadatas"]}
    assert "cvs/cv_alice" not in doc_ids


def test_deleted_document_removed_from_hash_state(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    cvs_dir = docs_dir / "cvs"
    jds_dir = docs_dir / "job_descriptions"
    cvs_dir.mkdir()
    jds_dir.mkdir()
    alice_path = cvs_dir / "cv_alice.md"
    alice_path.write_text("# Alice\n\n## Summary\n\nFrontend.", encoding="utf-8")
    (jds_dir / "jd.md").write_text("# Job\n\n## Requirements\n\nPython.", encoding="utf-8")
    run_indexing(settings, embed_fn)

    alice_path.unlink()
    run_indexing(settings, embed_fn)

    stored = json.loads(_hash_file_path(chroma_dir).read_text())
    assert "cvs/cv_alice" not in stored


# ---------------------------------------------------------------------------
# run_indexing — empty / no documents
# ---------------------------------------------------------------------------

def test_no_documents_returns_empty_status(tmp_path: Path, embed_fn) -> None:
    """An empty documents directory is valid; run_indexing returns an empty status."""
    settings, docs_dir, _ = _make_settings(tmp_path)
    # Create the subdirectory structure but leave them empty.
    (docs_dir / "cvs").mkdir()
    (docs_dir / "job_descriptions").mkdir()

    status = run_indexing(settings, embed_fn)

    assert status == {}


def test_only_discovered_types_appear_in_status(tmp_path: Path, embed_fn) -> None:
    """If only CV files are present, only CV entries appear in status."""
    settings, docs_dir, _ = _make_settings(tmp_path)
    (docs_dir / "cvs").mkdir()
    (docs_dir / "cvs" / "cv.md").write_text(
        "# CV\n\n## Summary\n\nEngineer.", encoding="utf-8"
    )
    # No job_descriptions directory.

    status = run_indexing(settings, embed_fn)

    assert all(k.startswith(("cvs/", "_")) for k in status)
    assert status[CV_DOC_ID] == "indexed"


# ---------------------------------------------------------------------------
# Indexing fingerprint
# ---------------------------------------------------------------------------

def test_fingerprint_stored_in_hash_file(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)

    run_indexing(settings, embed_fn)

    stored = json.loads(_hash_file_path(chroma_dir).read_text())
    assert _FINGERPRINT_KEY in stored
    assert stored[_FINGERPRINT_KEY]  # non-empty string


def test_fingerprint_changes_with_chunker_version(monkeypatch) -> None:
    model = "text-embedding-3-small"
    fp_before = _compute_indexing_fingerprint(model, "documents")
    monkeypatch.setattr("app.document_processor.CHUNKER_VERSION", "bumped-for-test")
    fp_after = _compute_indexing_fingerprint(model, "documents")
    assert fp_before != fp_after


def test_chunker_version_change_triggers_reindex(
    tmp_path: Path, embed_fn, monkeypatch
) -> None:
    """Documents must be re-indexed when the indexing fingerprint changes,
    even if the source files are unchanged."""
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)  # first run — indexed

    monkeypatch.setattr("app.document_processor.CHUNKER_VERSION", "bumped-for-test")

    status = run_indexing(settings, embed_fn)  # second run — files unchanged

    assert status[CV_DOC_ID] == "indexed"
    assert status[JD_DOC_ID] == "indexed"


def test_fingerprint_updated_after_version_change(
    tmp_path: Path, embed_fn, monkeypatch
) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)

    monkeypatch.setattr("app.document_processor.CHUNKER_VERSION", "bumped-for-test")
    run_indexing(settings, embed_fn)

    stored = json.loads(_hash_file_path(chroma_dir).read_text())
    assert stored[_FINGERPRINT_KEY] == _compute_indexing_fingerprint(
        "text-embedding-3-small", settings.chroma_collection_name
    )


def test_no_reindex_when_fingerprint_and_docs_unchanged(
    tmp_path: Path, embed_fn
) -> None:
    """When neither source files nor the indexing fingerprint change, all
    documents must be skipped and no embeddings generated."""
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)

    status = run_indexing(settings, embed_fn)

    assert status[CV_DOC_ID] == "skipped"
    assert status[JD_DOC_ID] == "skipped"


# ---------------------------------------------------------------------------
# Embedding model fingerprint
# ---------------------------------------------------------------------------

def test_fingerprint_changes_with_embedding_model() -> None:
    """Different embedding models must produce different fingerprints."""
    fp_small = _compute_indexing_fingerprint("text-embedding-3-small", "documents")
    fp_large = _compute_indexing_fingerprint("text-embedding-3-large", "documents")
    assert fp_small != fp_large


def test_embedding_model_change_triggers_reindex(tmp_path: Path, embed_fn) -> None:
    """Changing the embedding model must force re-indexing of all documents."""
    settings_v1, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings_v1, embed_fn)

    # Same data, same chunks, different embedding model.
    settings_v2 = Settings(
        openai_api_key="test-key",
        documents_path=docs_dir,
        chroma_path=chroma_dir,
        chroma_collection_name=settings_v1.chroma_collection_name,
        embedding_model="text-embedding-3-large",
    )

    status = run_indexing(settings_v2, embed_fn)

    assert status[CV_DOC_ID] == "indexed"
    assert status[JD_DOC_ID] == "indexed"


def test_fingerprint_updated_after_model_change(tmp_path: Path, embed_fn) -> None:
    """The stored fingerprint must reflect the new model after a successful run."""
    settings_v1, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings_v1, embed_fn)

    settings_v2 = Settings(
        openai_api_key="test-key",
        documents_path=docs_dir,
        chroma_path=chroma_dir,
        chroma_collection_name=settings_v1.chroma_collection_name,
        embedding_model="text-embedding-3-large",
    )
    run_indexing(settings_v2, embed_fn)

    stored = json.loads(_hash_file_path(chroma_dir).read_text())
    assert stored[_FINGERPRINT_KEY] == _compute_indexing_fingerprint(
        "text-embedding-3-large", settings_v2.chroma_collection_name
    )


# ---------------------------------------------------------------------------
# Collection name fingerprint
# ---------------------------------------------------------------------------

def _counting(embed_fn):
    """Wrap embed_fn, recording the texts of every call."""
    calls: list[list[str]] = []

    def counted(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return embed_fn(texts)

    return counted, calls


def test_fingerprint_changes_with_collection_name() -> None:
    model = "text-embedding-3-small"
    assert _compute_indexing_fingerprint(model, "first") != _compute_indexing_fingerprint(
        model, "second"
    )


def test_collection_name_change_triggers_reindex(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)
    renamed = settings.model_copy(
        update={"chroma_collection_name": f"{settings.chroma_collection_name}_new"}
    )

    status = run_indexing(renamed, embed_fn)

    assert status == {CV_DOC_ID: "indexed", JD_DOC_ID: "indexed"}
    assert get_collection(chroma_dir, renamed.chroma_collection_name).count() == 2


def test_unchanged_collection_name_makes_no_embedding_calls(
    tmp_path: Path, embed_fn
) -> None:
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)
    counted, calls = _counting(embed_fn)

    status = run_indexing(settings, counted)

    assert status == {CV_DOC_ID: "skipped", JD_DOC_ID: "skipped"}
    assert calls == []


# ---------------------------------------------------------------------------
# Failed re-indexing
# ---------------------------------------------------------------------------

def _failing_embed_fn(texts: list[str]) -> list[list[float]]:
    raise RuntimeError("embedding unavailable")


def _snapshot(settings: Settings) -> dict[str, tuple[str, list[float]]]:
    """Every stored chunk: id -> (text, vector)."""
    collection = get_collection(settings.chroma_path, settings.chroma_collection_name)
    stored = collection.get(include=["documents", "embeddings"])
    return {
        chunk_id: (text, [float(v) for v in vector])
        for chunk_id, text, vector in zip(
            stored["ids"], stored["documents"], stored["embeddings"]
        )
    }


def _stored_state(chroma_dir: Path) -> dict[str, str]:
    return json.loads(_hash_file_path(chroma_dir).read_text())


def test_failed_reindex_keeps_previous_chunks_and_is_retried(
    tmp_path: Path, embed_fn
) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir, cv_text="# CV\n\n## Summary\n\nOriginal content.")
    run_indexing(settings, embed_fn)
    chunks_before, state_before = _snapshot(settings), _stored_state(chroma_dir)
    _write_docs(docs_dir, cv_text="# CV\n\n## Summary\n\nNew content.")

    status = run_indexing(settings, _failing_embed_fn)

    assert status[CV_DOC_ID] == "error: embedding unavailable"
    assert status[JD_DOC_ID] == "skipped"
    assert _snapshot(settings) == chunks_before
    assert _stored_state(chroma_dir) == state_before

    counted, calls = _counting(embed_fn)
    retry = run_indexing(settings, counted)

    assert retry[CV_DOC_ID] == "indexed"
    assert len(calls) == 1  # embedded once, not once per step
    texts = [text for text, _ in _snapshot(settings).values()]
    assert any("New content" in t for t in texts)
    assert not any("Original content" in t for t in texts)
    assert _stored_state(chroma_dir)[CV_DOC_ID] == compute_file_hash(
        docs_dir / "cvs" / "cv.md"
    )


def test_reindex_removes_chunks_a_shorter_document_no_longer_has(
    tmp_path: Path, embed_fn
) -> None:
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir, cv_text="# CV\n\n## A\n\nOne.\n\n## B\n\nTwo.\n\n## C\n\nThree.")
    run_indexing(settings, embed_fn)
    _write_docs(docs_dir, cv_text="# CV\n\n## A\n\nOnly.")

    run_indexing(settings, embed_fn)

    assert sorted(_snapshot(settings)) == ["cvs-cv-0", "job_descriptions-job_description-0"]


def test_failure_during_fingerprint_change_keeps_old_fingerprint_and_data(
    tmp_path: Path, embed_fn, monkeypatch
) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)
    chunks_before, state_before = _snapshot(settings), _stored_state(chroma_dir)
    monkeypatch.setattr("app.document_processor.CHUNKER_VERSION", "bumped-for-test")

    def fails_for_the_cv(texts: list[str]) -> list[list[float]]:
        if any("Experienced engineer" in t for t in texts):
            raise RuntimeError("embedding unavailable")
        return embed_fn(texts)

    status = run_indexing(settings, fails_for_the_cv)

    # One failure does not stop the other document.
    assert status[CV_DOC_ID].startswith("error:")
    assert status[JD_DOC_ID] == "indexed"
    assert _stored_state(chroma_dir)[_FINGERPRINT_KEY] == state_before[_FINGERPRINT_KEY]
    assert _snapshot(settings) == chunks_before

    assert run_indexing(settings, embed_fn) == {
        CV_DOC_ID: "indexed", JD_DOC_ID: "indexed"
    }
    assert _stored_state(chroma_dir)[_FINGERPRINT_KEY] != state_before[_FINGERPRINT_KEY]

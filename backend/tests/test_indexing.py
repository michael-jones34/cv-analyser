import json
from pathlib import Path

import pytest

from app.config import Settings
from app.indexing import (
    DOCUMENT_SOURCES,
    _FINGERPRINT_KEY,
    _compute_chunker_fingerprint,
    _hash_file_path,
    compute_file_hash,
    run_indexing,
)
from app.vector_store import get_collection


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_docs(docs_dir: Path, cv_text: str = None, jd_text: str = None) -> None:
    """Write both document files to docs_dir."""
    (docs_dir / "cv.md").write_text(
        cv_text or "# CV\n\n## Summary\n\nExperienced engineer.",
        encoding="utf-8",
    )
    (docs_dir / "job_description.md").write_text(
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
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)

    status = run_indexing(settings, embed_fn)

    assert status["cv"] == "indexed"
    assert status["job_description"] == "indexed"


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
    for source, filename in DOCUMENT_SOURCES.items():
        expected = compute_file_hash(docs_dir / filename)
        assert stored[source] == expected


# ---------------------------------------------------------------------------
# run_indexing — second run, unchanged
# ---------------------------------------------------------------------------

def test_unchanged_documents_are_skipped(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)  # first run

    status = run_indexing(settings, embed_fn)  # second run, nothing changed

    assert status["cv"] == "skipped"
    assert status["job_description"] == "skipped"


# ---------------------------------------------------------------------------
# run_indexing — second run, one document changed
# ---------------------------------------------------------------------------

def test_changed_document_is_reindexed(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)

    # Update only cv.md.
    (docs_dir / "cv.md").write_text(
        "# CV\n\n## Summary\n\nUpdated experience.", encoding="utf-8"
    )

    status = run_indexing(settings, embed_fn)

    assert status["cv"] == "indexed"
    assert status["job_description"] == "skipped"


def test_reindex_replaces_old_chunks(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir, cv_text="# CV\n\n## Summary\n\nOriginal content.")
    run_indexing(settings, embed_fn)

    collection = get_collection(chroma_dir, settings.chroma_collection_name)
    count_after_first = collection.count()

    # Replace cv.md with content that produces the same number of chunks.
    _write_docs(docs_dir, cv_text="# CV\n\n## Summary\n\nReplaced content.")
    run_indexing(settings, embed_fn)

    # Verify the stored text is the new content.
    results = collection.get(where={"source": "cv"}, include=["documents"])
    assert any("Replaced content" in doc for doc in results["documents"])
    assert not any("Original content" in doc for doc in results["documents"])


def test_hash_updated_for_changed_document(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)

    new_cv_text = "# CV\n\n## Summary\n\nChanged."
    (docs_dir / "cv.md").write_text(new_cv_text, encoding="utf-8")
    run_indexing(settings, embed_fn)

    stored = json.loads(_hash_file_path(chroma_dir).read_text())
    assert stored["cv"] == compute_file_hash(docs_dir / "cv.md")


# ---------------------------------------------------------------------------
# run_indexing — missing documents
# ---------------------------------------------------------------------------

def test_missing_cv_raises_before_indexing(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    # Only create job_description.md.
    (docs_dir / "job_description.md").write_text("# Job", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="cv.md"):
        run_indexing(settings, embed_fn)

    # Chroma directory must not have been created.
    assert not chroma_dir.exists()


def test_missing_jd_raises_before_indexing(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    (docs_dir / "cv.md").write_text("# CV", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="job_description.md"):
        run_indexing(settings, embed_fn)


# ---------------------------------------------------------------------------
# Chunker fingerprint
# ---------------------------------------------------------------------------

def test_fingerprint_stored_in_hash_file(tmp_path: Path, embed_fn) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)

    run_indexing(settings, embed_fn)

    stored = json.loads(_hash_file_path(chroma_dir).read_text())
    assert _FINGERPRINT_KEY in stored
    assert stored[_FINGERPRINT_KEY]  # non-empty string


def test_compute_chunker_fingerprint_changes_with_version(monkeypatch) -> None:
    fp_before = _compute_chunker_fingerprint()
    monkeypatch.setattr("app.document_processor.CHUNKER_VERSION", "bumped-for-test")
    fp_after = _compute_chunker_fingerprint()
    assert fp_before != fp_after


def test_chunker_version_change_triggers_reindex(
    tmp_path: Path, embed_fn, monkeypatch
) -> None:
    """Documents must be re-indexed when the chunker fingerprint changes,
    even if the source files are unchanged."""
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)  # first run — indexed

    monkeypatch.setattr("app.document_processor.CHUNKER_VERSION", "bumped-for-test")

    status = run_indexing(settings, embed_fn)  # second run — files unchanged

    assert status["cv"] == "indexed"
    assert status["job_description"] == "indexed"


def test_fingerprint_updated_after_version_change(
    tmp_path: Path, embed_fn, monkeypatch
) -> None:
    settings, docs_dir, chroma_dir = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)

    monkeypatch.setattr("app.document_processor.CHUNKER_VERSION", "bumped-for-test")
    run_indexing(settings, embed_fn)

    stored = json.loads(_hash_file_path(chroma_dir).read_text())
    assert stored[_FINGERPRINT_KEY] == _compute_chunker_fingerprint()


def test_no_reindex_when_fingerprint_and_docs_unchanged(
    tmp_path: Path, embed_fn
) -> None:
    """When neither source files nor the chunker fingerprint change, all
    documents must be skipped and no embeddings generated."""
    settings, docs_dir, _ = _make_settings(tmp_path)
    _write_docs(docs_dir)
    run_indexing(settings, embed_fn)

    status = run_indexing(settings, embed_fn)

    assert status["cv"] == "skipped"
    assert status["job_description"] == "skipped"

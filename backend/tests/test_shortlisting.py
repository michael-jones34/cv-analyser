"""Tests for the vector-based job shortlisting module.

No real OpenAI API calls are made. All embeddings use the deterministic
embed_fn fixture from conftest.py (MD5-derived 4-dimensional vectors).
"""
from unittest.mock import patch

import pytest
from chromadb import Collection

from app.document_processor import Chunk
from app.shortlisting import _aggregate_scores, build_shortlist
from app.vector_store import index_documents

# ---------------------------------------------------------------------------
# Test data builders
# ---------------------------------------------------------------------------

def _chunk(document_type: str, document_id: str, section: str, text: str, idx: int) -> Chunk:
    id_prefix = document_id.replace("/", "-")
    return Chunk(
        id=f"{id_prefix}-{idx}",
        text=text,
        document_type=document_type,
        document_id=document_id,
        section=section,
        chunk_index=idx,
    )


def _cv(doc_id: str, texts: list[str]) -> list[Chunk]:
    return [_chunk("cv", doc_id, "Summary", t, i) for i, t in enumerate(texts)]


def _jd(doc_id: str, texts: list[str]) -> list[Chunk]:
    return [_chunk("job_description", doc_id, "Requirements", t, i) for i, t in enumerate(texts)]


# ---------------------------------------------------------------------------
# _aggregate_scores — pure unit tests (no Chroma)
# ---------------------------------------------------------------------------

def _result(doc_id: str, chunk_id: str, distance: float) -> dict:
    return {
        "id": chunk_id,
        "document_id": doc_id,
        "document_type": "job_description",
        "section": "Requirements",
        "chunk_index": 0,
        "distance": distance,
        "text": "",
    }


def test_aggregate_scores_basic() -> None:
    """One CV chunk, one JD result: score = max(0, 1 - distance) / 1."""
    result = _aggregate_scores(
        cv_chunk_ids=["cv-0"],
        per_chunk_results=[[_result("jd/jd_a", "jd-a-0", 0.3)]],
    )

    assert len(result) == 1
    assert result[0].document_id == "jd/jd_a"
    assert result[0].score == pytest.approx(0.7)


def test_aggregate_clips_negative_similarity() -> None:
    """Distance > 1 (negative cosine similarity) must be clipped to 0."""
    result = _aggregate_scores(
        cv_chunk_ids=["cv-0"],
        per_chunk_results=[[_result("jd/jd_a", "jd-a-0", 1.5)]],
    )

    assert result[0].score == pytest.approx(0.0)
    assert result[0].matches[0].similarity == pytest.approx(0.0)
    assert result[0].matches[0].distance == pytest.approx(1.5)


def test_aggregate_keeps_original_distance_in_match() -> None:
    """The original distance must be preserved in MatchDetail even when clipped."""
    result = _aggregate_scores(
        cv_chunk_ids=["cv-0"],
        per_chunk_results=[[_result("jd/jd_a", "jd-a-0", 1.2)]],
    )
    assert result[0].matches[0].distance == pytest.approx(1.2)
    assert result[0].matches[0].similarity == pytest.approx(0.0)


def test_aggregate_keeps_best_jd_chunk_per_cv_chunk() -> None:
    """When a JD has two results for the same CV chunk, only the better one counts."""
    results = _aggregate_scores(
        cv_chunk_ids=["cv-0"],
        per_chunk_results=[[
            _result("jd/jd_a", "jd-a-0", 0.4),   # similarity 0.6
            _result("jd/jd_a", "jd-a-1", 0.2),   # similarity 0.8 — better
        ]],
    )

    assert len(results) == 1
    assert len(results[0].matches) == 1
    assert results[0].matches[0].jd_chunk_id == "jd-a-1"
    assert results[0].score == pytest.approx(0.8)


def test_aggregate_averages_by_total_cv_chunks() -> None:
    """Score is divided by total CV chunks, including those with no JD match."""
    # 2 CV chunks; JD only appears in chunk 0 (similarity 0.8), not chunk 1.
    result = _aggregate_scores(
        cv_chunk_ids=["cv-0", "cv-1"],
        per_chunk_results=[
            [_result("jd/jd_a", "jd-a-0", 0.2)],  # similarity 0.8
            [],                                      # no results
        ],
    )

    assert result[0].score == pytest.approx(0.4)   # 0.8 / 2, not 0.8 / 1


def test_aggregate_accumulates_across_cv_chunks() -> None:
    """JD appearing in both CV chunk queries accumulates both contributions."""
    result = _aggregate_scores(
        cv_chunk_ids=["cv-0", "cv-1"],
        per_chunk_results=[
            [_result("jd/jd_a", "jd-a-0", 0.2)],  # similarity 0.8
            [_result("jd/jd_a", "jd-a-0", 0.4)],  # similarity 0.6
        ],
    )

    assert result[0].score == pytest.approx(0.7)   # (0.8 + 0.6) / 2
    assert len(result[0].matches) == 2


def test_aggregate_absent_jd_not_included() -> None:
    """JDs that never appear in any query's results are not returned."""
    # JD B appears in no results; only JD A is returned.
    result = _aggregate_scores(
        cv_chunk_ids=["cv-0"],
        per_chunk_results=[[_result("jd/jd_a", "jd-a-0", 0.3)]],
    )

    doc_ids = {e.document_id for e in result}
    assert "jd/jd_b" not in doc_ids


def test_aggregate_sorts_descending_by_score() -> None:
    result = _aggregate_scores(
        cv_chunk_ids=["cv-0"],
        per_chunk_results=[[
            _result("jd/jd_a", "jd-a-0", 0.6),  # similarity 0.4
            _result("jd/jd_b", "jd-b-0", 0.2),  # similarity 0.8
        ]],
    )

    assert result[0].document_id == "jd/jd_b"
    assert result[1].document_id == "jd/jd_a"


def test_aggregate_tie_breaker_by_document_id() -> None:
    """Equal scores are broken deterministically by document_id (ascending)."""
    result = _aggregate_scores(
        cv_chunk_ids=["cv-0"],
        per_chunk_results=[[
            _result("jd/jd_b", "jd-b-0", 0.3),  # similarity 0.7
            _result("jd/jd_a", "jd-a-0", 0.3),  # similarity 0.7
        ]],
    )

    assert result[0].document_id == "jd/jd_a"
    assert result[1].document_id == "jd/jd_b"


def test_aggregate_empty_cv_chunk_ids_returns_empty() -> None:
    result = _aggregate_scores(cv_chunk_ids=[], per_chunk_results=[])
    assert result == []


def test_aggregate_empty_results_returns_empty() -> None:
    result = _aggregate_scores(
        cv_chunk_ids=["cv-0", "cv-1"],
        per_chunk_results=[[], []],
    )
    assert result == []


# ---------------------------------------------------------------------------
# build_shortlist — integration tests with Chroma
# ---------------------------------------------------------------------------

def test_build_shortlist_no_embed_fn_required(collection: Collection, embed_fn) -> None:
    """build_shortlist must not require an embed_fn argument."""
    cv_chunks = _cv("cvs/alice", ["Experienced Python engineer."])
    jd_chunks = _jd("job_descriptions/jd_a", ["Python and Django required."])
    index_documents(collection, cv_chunks + jd_chunks, embed_fn)

    # build_shortlist does not accept embed_fn — verify it runs without one.
    result = build_shortlist(collection, "cvs/alice").entries

    assert isinstance(result, list)


def test_build_shortlist_returns_jd_documents_only(collection: Collection, embed_fn) -> None:
    """All returned entries must be job descriptions, not CVs."""
    cv_chunks = _cv("cvs/alice", ["Experienced Python engineer."])
    jd_chunks = _jd("job_descriptions/jd_a", ["Python required."]) + \
                _jd("job_descriptions/jd_b", ["Django and Python."])
    index_documents(collection, cv_chunks + jd_chunks, embed_fn)

    result = build_shortlist(collection, "cvs/alice").entries

    for entry in result:
        assert entry.document_id.startswith("job_descriptions/")
    for entry in result:
        for match in entry.matches:
            assert not match.jd_chunk_id.startswith("cvs-")


def test_build_shortlist_empty_cv_returns_empty_list(collection: Collection, embed_fn) -> None:
    """CV not in Chroma → empty list, no error."""
    jd_chunks = _jd("job_descriptions/jd_a", ["Python required."])
    index_documents(collection, jd_chunks, embed_fn)

    result = build_shortlist(collection, "cvs/nonexistent").entries

    assert result == []


def test_build_shortlist_no_jds_indexed_returns_empty_list(collection: Collection, embed_fn) -> None:
    """Only CV chunks in collection → empty list."""
    cv_chunks = _cv("cvs/alice", ["Experienced Python engineer."])
    index_documents(collection, cv_chunks, embed_fn)

    result = build_shortlist(collection, "cvs/alice").entries

    assert result == []


def test_build_shortlist_multiple_cvs_uses_selected_cv_only(collection: Collection, embed_fn) -> None:
    """Only the selected CV's chunks must influence the result."""
    cv_alice = _cv("cvs/alice", ["Python and backend experience."])
    cv_bob = _cv("cvs/bob", ["Frontend and React experience."])
    jd_chunks = _jd("job_descriptions/jd_a", ["Python backend role."])
    index_documents(collection, cv_alice + cv_bob + jd_chunks, embed_fn)

    result = build_shortlist(collection, "cvs/alice").entries

    # Every match must reference Alice's chunk IDs, not Bob's.
    for entry in result:
        for match in entry.matches:
            assert match.cv_chunk_id.startswith("cvs-alice-"), (
                f"Expected Alice's chunk, got '{match.cv_chunk_id}'"
            )


def test_build_shortlist_uses_stored_embeddings(collection: Collection, embed_fn) -> None:
    """Verify build_shortlist reads embeddings from Chroma, not an external API.

    Done by patching query_by_embeddings to intercept the call: if the CV's
    stored embeddings were retrieved correctly, the patch receives non-empty
    vectors. If build_shortlist had tried to call embed_fn, we'd see that
    instead (but embed_fn is not passed and there's no code path for it).
    """
    cv_chunks = _cv("cvs/alice", ["Python engineer.", "Led backend teams."])
    jd_chunks = _jd("job_descriptions/jd_a", ["Python required."])
    index_documents(collection, cv_chunks + jd_chunks, embed_fn)

    captured = []

    def spy_query(coll, embeddings, **kwargs):
        captured.append(embeddings)
        # Delegate to the real implementation.
        from app.vector_store import query_by_embeddings as real_qbe
        return real_qbe(coll, embeddings, **kwargs)

    with patch("app.shortlisting.query_by_embeddings", side_effect=spy_query):
        build_shortlist(collection, "cvs/alice")

    assert len(captured) == 1          # single batch call
    batch = captured[0]
    assert len(batch) == 2             # one vector per CV chunk
    assert all(isinstance(v, list) for v in batch)
    assert all(len(v) > 0 for v in batch)


def test_build_shortlist_single_batch_query(collection: Collection, embed_fn) -> None:
    """All CV chunk embeddings are sent in one batch, not one call per chunk."""
    cv_chunks = _cv("cvs/alice", ["Python.", "Django.", "FastAPI."])
    jd_chunks = _jd("job_descriptions/jd_a", ["Python and Django required."])
    index_documents(collection, cv_chunks + jd_chunks, embed_fn)

    call_count = []

    def counting_query(coll, embeddings, **kwargs):
        call_count.append(len(embeddings))
        from app.vector_store import query_by_embeddings as real_qbe
        return real_qbe(coll, embeddings, **kwargs)

    with patch("app.shortlisting.query_by_embeddings", side_effect=counting_query):
        build_shortlist(collection, "cvs/alice")

    assert len(call_count) == 1, (
        f"Expected 1 batch call, got {len(call_count)} calls"
    )
    assert call_count[0] == 3, (
        f"Expected 3 embeddings in the batch, got {call_count[0]}"
    )


def test_build_shortlist_result_sorted_descending(collection: Collection, embed_fn) -> None:
    """Returned entries must be ordered by score, highest first."""
    cv_chunks = _cv("cvs/alice", ["Python and Django backend."])
    jd_chunks = (
        _jd("job_descriptions/jd_a", ["Python required."]) +
        _jd("job_descriptions/jd_b", ["Completely unrelated content about gardening."])
    )
    index_documents(collection, cv_chunks + jd_chunks, embed_fn)

    result = build_shortlist(collection, "cvs/alice").entries

    scores = [e.score for e in result]
    assert scores == sorted(scores, reverse=True)


def test_build_shortlist_match_detail_fields(collection: Collection, embed_fn) -> None:
    """Every MatchDetail must carry all four required fields with valid types."""
    cv_chunks = _cv("cvs/alice", ["Python engineer."])
    jd_chunks = _jd("job_descriptions/jd_a", ["Python required."])
    index_documents(collection, cv_chunks + jd_chunks, embed_fn)

    result = build_shortlist(collection, "cvs/alice").entries

    assert result, "Expected at least one entry"
    for entry in result:
        for match in entry.matches:
            assert isinstance(match.cv_chunk_id, str)
            assert isinstance(match.jd_chunk_id, str)
            assert isinstance(match.distance, float)
            assert isinstance(match.similarity, float)
            assert match.similarity == pytest.approx(max(0.0, 1.0 - match.distance))

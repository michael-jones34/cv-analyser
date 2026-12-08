"""The /shortlist scoring breakdown.

Embeddings are unit vectors at chosen angles, so every cosine distance, and
therefore every score, is known in advance. No OpenAI calls.
"""
import math
from pathlib import Path
from unittest.mock import patch

import pytest
from chromadb import Collection
from fastapi.testclient import TestClient

from app import main, shortlisting
from app.config import Settings
from app.document_processor import Chunk
from app.vector_store import index_documents

CV_ID = "cvs/alice"
NEAR = "job_descriptions/near"  # five chunks close to most of the CV
FAR = "job_descriptions/far"  # similar, but usually outside the top five
NEVER = "job_descriptions/never"  # never retrieved

# Eleven CV chunks: ten at 30 degrees and a final one at 90.
CV_ANGLES = [30] * 10 + [90]
JD_ANGLES = {NEAR: [0, 1, 2, 3, 4], FAR: [90, 91], NEVER: [210]}


def _cos(degrees: float) -> float:
    return math.cos(math.radians(degrees))


def _chunks(document_type: str, document_id: str, angles: list[int]) -> list[Chunk]:
    prefix = document_id.replace("/", "-")
    return [
        Chunk(
            id=f"{prefix}-{i}",
            text=f"{prefix} text {i} @{angle}",
            document_type=document_type,
            document_id=document_id,
            section=f"{prefix} section {i}",
            chunk_index=i,
        )
        for i, angle in enumerate(angles)
    ]


def _embed(texts: list[str]) -> list[list[float]]:
    angles = [float(text.rsplit("@", 1)[1]) for text in texts]
    return [[_cos(a), math.sin(math.radians(a))] for a in angles]


@pytest.fixture
def body(tmp_path: Path, collection: Collection) -> dict:
    """The JSON response of POST /shortlist for the data above."""
    (tmp_path / "cvs").mkdir()
    (tmp_path / "cvs" / "alice.md").write_text("# Alice", encoding="utf-8")
    chunks = _chunks("cv", CV_ID, CV_ANGLES)
    for document_id, angles in JD_ANGLES.items():
        chunks += _chunks("job_description", document_id, angles)
    index_documents(collection, chunks, _embed)

    app = main.create_app(lifespan=None)
    app.dependency_overrides[main.get_settings] = lambda: Settings(
        openai_api_key="test-key", documents_path=tmp_path
    )
    app.dependency_overrides[main.get_document_collection] = lambda: collection
    response = TestClient(app).post("/shortlist", json={"cv_document_id": CV_ID})
    assert response.status_code == 200
    return response.json()


def _ranking(body: dict, document_id: str) -> dict:
    return next(r for r in body["rankings"] if r["document_id"] == document_id)


def test_cv_chunks_are_complete_with_text_and_section(body: dict) -> None:
    assert body["cv_chunks"] == [
        {
            "chunk_id": f"cvs-alice-{i}",
            "chunk_index": i,
            "section": f"cvs-alice section {i}",
            "text": f"cvs-alice text {i} @{angle}",
        }
        for i, angle in enumerate(CV_ANGLES)
    ]


def test_every_breakdown_lists_each_cv_chunk_once_in_order(body: dict) -> None:
    expected = [chunk["chunk_id"] for chunk in body["cv_chunks"]]
    assert expected[-1] == "cvs-alice-10"
    for ranking in body["rankings"]:
        assert [e["cv_chunk_id"] for e in ranking["breakdown"]] == expected


def test_unmatched_chunks_are_null_and_contribute_zero(body: dict) -> None:
    breakdown = _ranking(body, FAR)["breakdown"]

    # FAR is similar to these chunks (cos 60 = 0.5), but five NEAR chunks are
    # closer, and the limit is five across all jobs rather than five per job.
    for entry in breakdown[:10]:
        assert entry["match"] is None
        assert entry["contribution"] == 0.0
    assert breakdown[10]["match"] is not None


def test_match_carries_the_best_jd_chunk(body: dict) -> None:
    entry = _ranking(body, NEAR)["breakdown"][0]
    match = entry["match"]

    assert match["jd_chunk_id"] == "job_descriptions-near-4"
    assert match["section"] == "job_descriptions-near section 4"
    assert match["text"] == "job_descriptions-near text 4 @4"
    assert match["similarity"] == pytest.approx(_cos(26), abs=1e-6)
    assert match["distance"] == pytest.approx(1 - _cos(26), abs=1e-6)
    assert entry["contribution"] == match["similarity"]


def test_contributions_reproduce_each_score(body: dict) -> None:
    for ranking in body["rankings"]:
        total = sum(e["contribution"] for e in ranking["breakdown"])
        assert total / len(body["cv_chunks"]) == pytest.approx(ranking["score"])


def test_scores_order_and_omitted_jobs_follow_the_algorithm(body: dict) -> None:
    assert [r["document_id"] for r in body["rankings"]] == [NEAR, FAR]
    assert _ranking(body, NEAR)["score"] == pytest.approx(
        (10 * _cos(26) + _cos(86)) / 11, abs=1e-6
    )
    assert _ranking(body, FAR)["score"] == pytest.approx(1 / 11, abs=1e-6)


def test_scoring_still_retrieves_five_jd_chunks_per_cv_chunk(
    collection: Collection,
) -> None:
    index_documents(
        collection,
        _chunks("cv", CV_ID, CV_ANGLES)
        + _chunks("job_description", NEAR, JD_ANGLES[NEAR]),
        _embed,
    )

    with patch.object(
        shortlisting, "query_by_embeddings", wraps=shortlisting.query_by_embeddings
    ) as query:
        result = shortlisting.build_shortlist(collection, CV_ID)

    assert query.call_args.kwargs["n_results"] == 5
    assert query.call_args.kwargs["document_type_filter"] == "job_description"
    # The returned chunks are the ones that were queried, in the same order.
    queried = query.call_args.args[1]
    returned = _embed([chunk.text for chunk in result.cv_chunks])
    assert len(queried) == len(returned)
    for sent, expected in zip(queried, returned):
        assert sent == pytest.approx(expected, abs=1e-6)

from chromadb import Collection

from app.document_processor import Chunk
from app.vector_store import delete_by_document_id, index_documents, retrieve


def _make_chunk(
    document_type: str,
    document_id: str,
    section: str,
    text: str,
    idx: int,
) -> Chunk:
    id_prefix = document_id.replace("/", "-")
    return Chunk(
        id=f"{id_prefix}-{idx}",
        text=text,
        document_type=document_type,
        document_id=document_id,
        section=section,
        chunk_index=idx,
    )


CV_CHUNKS = [
    _make_chunk("cv", "cvs/cv", "Summary", "Experienced engineer with Python expertise.", 0),
    _make_chunk("cv", "cvs/cv", "Experience", "Led backend development at Acme Corp.", 1),
]

JD_CHUNKS = [
    _make_chunk("job_description", "job_descriptions/jd", "Requirements", "Requires five years of Python experience.", 0),
    _make_chunk("job_description", "job_descriptions/jd", "Responsibilities", "Build scalable data pipelines.", 1),
]


def test_index_and_count(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    assert collection.count() == 4


def test_indexed_metadata_is_stored(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    result = collection.get(ids=["cvs-cv-0"], include=["metadatas"])
    meta = result["metadatas"][0]

    assert meta["document_type"] == "cv"
    assert meta["document_id"] == "cvs/cv"
    assert meta["section"] == "Summary"
    assert meta["chunk_index"] == 0


def test_retrieve_returns_distance_field(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    results = retrieve(collection, "Python engineer", embed_fn, n_results=2)

    assert len(results) == 2
    for r in results:
        assert "distance" in r
        assert isinstance(r["distance"], float)


def test_retrieve_returns_document_type_and_id(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    results = retrieve(collection, "Python engineer", embed_fn, n_results=2)

    for r in results:
        assert r["document_type"] == "cv"
        assert r["document_id"] == "cvs/cv"


def test_retrieve_closest_chunk_has_lowest_distance(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    # Query with the exact text of CV_CHUNKS[0]; its embedding is identical to the stored one.
    results = retrieve(collection, CV_CHUNKS[0].text, embed_fn, n_results=2)

    assert results[0]["document_type"] == "cv"
    assert results[0]["chunk_index"] == 0
    assert results[0]["distance"] < results[1]["distance"]


def test_document_id_filter_restricts_results(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    results = retrieve(
        collection, "Python", embed_fn, n_results=4, document_id_filter="cvs/cv"
    )

    assert all(r["document_id"] == "cvs/cv" for r in results)


def test_document_type_filter_restricts_results(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    results = retrieve(
        collection, "Python", embed_fn, n_results=4, document_type_filter="cv"
    )

    assert all(r["document_type"] == "cv" for r in results)


def test_combined_filters(collection: Collection, embed_fn) -> None:
    """document_id_filter and document_type_filter combined with AND logic."""
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    results = retrieve(
        collection,
        "Python",
        embed_fn,
        n_results=4,
        document_id_filter="cvs/cv",
        document_type_filter="cv",
    )

    assert len(results) > 0
    assert all(r["document_id"] == "cvs/cv" for r in results)
    assert all(r["document_type"] == "cv" for r in results)


def test_delete_by_document_id_removes_correct_chunks(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    delete_by_document_id(collection, "cvs/cv")

    assert collection.count() == 2
    remaining = collection.get(include=["metadatas"])
    doc_ids = {m["document_id"] for m in remaining["metadatas"]}
    assert doc_ids == {"job_descriptions/jd"}


def test_index_is_idempotent(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    index_documents(collection, CV_CHUNKS, embed_fn)  # same chunks again

    assert collection.count() == 2  # no duplicates


def test_retrieve_on_empty_collection_returns_empty(collection: Collection, embed_fn) -> None:
    results = retrieve(collection, "anything", embed_fn, n_results=5)
    assert results == []


def test_retrieve_respects_n_results(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    results = retrieve(collection, "Python", embed_fn, n_results=2)

    assert len(results) <= 2


def test_retrieve_n_results_clamped_to_collection_size(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)  # 2 chunks
    results = retrieve(collection, "Python", embed_fn, n_results=10)

    assert len(results) == 2


def test_retrieve_n_results_clamped_to_filtered_size(collection: Collection, embed_fn) -> None:
    """n_results must be clamped to the filtered subset, not the total collection."""
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)  # 4 chunks total, 2 per type
    results = retrieve(
        collection, "Python", embed_fn, n_results=10, document_type_filter="cv"
    )

    assert len(results) == 2  # only 2 CV chunks exist

from chromadb import Collection

from app.document_processor import Chunk
from app.vector_store import delete_by_source, index_documents, retrieve


def _make_chunk(source: str, section: str, text: str, idx: int) -> Chunk:
    return Chunk(id=f"{source}-{idx}", text=text, source=source, section=section, chunk_index=idx)


CV_CHUNKS = [
    _make_chunk("cv", "Summary", "Experienced engineer with Python expertise.", 0),
    _make_chunk("cv", "Experience", "Led backend development at Acme Corp.", 1),
]

JD_CHUNKS = [
    _make_chunk("job_description", "Requirements", "Requires five years of Python experience.", 0),
    _make_chunk("job_description", "Responsibilities", "Build scalable data pipelines.", 1),
]


def test_index_and_count(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    assert collection.count() == 4


def test_indexed_metadata_is_stored(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    result = collection.get(ids=["cv-0"], include=["metadatas"])
    meta = result["metadatas"][0]

    assert meta["source"] == "cv"
    assert meta["section"] == "Summary"
    assert meta["chunk_index"] == 0


def test_retrieve_returns_distance_field(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    results = retrieve(collection, "Python engineer", embed_fn, n_results=2)

    assert len(results) == 2
    for r in results:
        assert "distance" in r
        assert isinstance(r["distance"], float)


def test_retrieve_closest_chunk_has_lowest_distance(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    # Query with the exact text of cv-0; its embedding is identical to the stored one.
    results = retrieve(collection, CV_CHUNKS[0].text, embed_fn, n_results=2)

    assert results[0]["source"] == "cv"
    assert results[0]["chunk_index"] == 0
    assert results[0]["distance"] < results[1]["distance"]


def test_source_filter_restricts_results(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    results = retrieve(collection, "Python", embed_fn, n_results=4, source_filter="cv")

    assert all(r["source"] == "cv" for r in results)


def test_delete_by_source_removes_correct_chunks(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    delete_by_source(collection, "cv")

    assert collection.count() == 2
    remaining = collection.get(include=["metadatas"])
    sources = {m["source"] for m in remaining["metadatas"]}
    assert sources == {"job_description"}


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

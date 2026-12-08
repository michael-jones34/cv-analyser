from unittest.mock import MagicMock

from chromadb import Collection

from app.document_processor import Chunk
from app.vector_store import (
    delete_by_document_id,
    get_document_chunks,
    index_documents,
    query_by_embeddings,
)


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


# ---------------------------------------------------------------------------
# get_document_chunks
# ---------------------------------------------------------------------------

def test_get_document_chunks_returns_vector_text_and_metadata(
    collection: Collection, embed_fn
) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    chunks = get_document_chunks(collection, "cvs/cv")

    stored = {c.id: (c.text, c.section, c.chunk_index) for c in CV_CHUNKS}
    assert {
        c["id"]: (c["text"], c["section"], c["chunk_index"]) for c in chunks
    } == stored
    for chunk in chunks:
        assert all(isinstance(v, float) for v in chunk["embedding"])


def test_get_document_chunks_sorts_by_chunk_index() -> None:
    """The order must not depend on the order the database returns records."""
    order = [2, 10, 0, 1]
    collection = MagicMock()
    collection.get.return_value = {
        "ids": [f"cvs-cv-{i}" for i in order],
        "embeddings": [[float(i), 1.0] for i in order],
        "documents": [f"text {i}" for i in order],
        "metadatas": [{"section": f"s{i}", "chunk_index": i} for i in order],
    }

    chunks = get_document_chunks(collection, "cvs/cv")

    assert [c["chunk_index"] for c in chunks] == [0, 1, 2, 10]
    # Each record keeps its own text and vector.
    for chunk in chunks:
        i = chunk["chunk_index"]
        assert (chunk["id"], chunk["text"], chunk["embedding"]) == (
            f"cvs-cv-{i}", f"text {i}", [float(i), 1.0]
        )


def test_get_document_chunks_returns_empty_for_unknown_document_id(
    collection: Collection, embed_fn
) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)

    assert get_document_chunks(collection, "cvs/nonexistent") == []


# ---------------------------------------------------------------------------
# query_by_embeddings
# ---------------------------------------------------------------------------

def test_query_by_embeddings_returns_one_list_per_query(
    collection: Collection, embed_fn
) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    embeddings = [cv.text for cv in CV_CHUNKS]
    # Use the embed_fn to produce valid query vectors.
    query_vecs = embed_fn(embeddings)

    results = query_by_embeddings(collection, query_vecs, n_results=2)

    assert len(results) == len(query_vecs)
    for result_list in results:
        assert isinstance(result_list, list)


def test_query_by_embeddings_returns_nearest_first_with_metadata(
    collection: Collection, embed_fn
) -> None:
    """Aggregation relies on each result's document_id and cosine distance."""
    index_documents(collection, CV_CHUNKS, embed_fn)

    results = query_by_embeddings(collection, embed_fn([CV_CHUNKS[0].text]))[0]

    assert [r["document_id"] for r in results] == ["cvs/cv", "cvs/cv"]
    assert results[0]["chunk_index"] == 0
    assert results[0]["distance"] < results[1]["distance"]


def test_query_by_embeddings_includes_chunk_id(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    query_vec = embed_fn([CV_CHUNKS[0].text])

    results = query_by_embeddings(collection, query_vec, n_results=2)

    for r in results[0]:
        assert "id" in r
        assert isinstance(r["id"], str)


def test_query_by_embeddings_document_type_filter(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)
    query_vec = embed_fn([CV_CHUNKS[0].text])

    results = query_by_embeddings(
        collection, query_vec, n_results=4, document_type_filter="job_description"
    )

    assert all(r["document_type"] == "job_description" for r in results[0])


def test_query_by_embeddings_n_results_clamped_to_filtered_count(
    collection: Collection, embed_fn
) -> None:
    index_documents(collection, CV_CHUNKS + JD_CHUNKS, embed_fn)  # 2 JD chunks
    query_vec = embed_fn([CV_CHUNKS[0].text])

    results = query_by_embeddings(
        collection, query_vec, n_results=10, document_type_filter="job_description"
    )

    assert len(results[0]) == 2  # only 2 JD chunks exist


def test_query_by_embeddings_empty_input_returns_empty(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    results = query_by_embeddings(collection, [], n_results=5)

    assert results == []


def test_query_by_embeddings_correct_result_association(
    collection: Collection, embed_fn
) -> None:
    """Results at index i must correspond to the query embedding at index i."""
    index_documents(collection, CV_CHUNKS, embed_fn)
    # Use the exact stored text so the i-th query returns the i-th chunk first.
    query_vecs = embed_fn([c.text for c in CV_CHUNKS])

    results = query_by_embeddings(collection, query_vecs, n_results=2)

    assert len(results) == 2
    # Each query's top result should be the chunk whose text was used as the query.
    assert results[0][0]["chunk_index"] == 0
    assert results[1][0]["chunk_index"] == 1

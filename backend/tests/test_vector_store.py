from chromadb import Collection

from app.document_processor import Chunk
from app.vector_store import (
    delete_by_document_id,
    get_chunk_embeddings,
    index_documents,
    query_by_embeddings,
    retrieve,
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


# ---------------------------------------------------------------------------
# get_chunk_embeddings
# ---------------------------------------------------------------------------

def test_get_chunk_embeddings_returns_id_and_vector_pairs(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    pairs = get_chunk_embeddings(collection, "cvs/cv")

    assert len(pairs) == 2
    for chunk_id, embedding in pairs:
        assert isinstance(chunk_id, str)
        assert isinstance(embedding, list)
        assert all(isinstance(v, float) for v in embedding)


def test_get_chunk_embeddings_preserves_chunk_ids(collection: Collection, embed_fn) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    pairs = get_chunk_embeddings(collection, "cvs/cv")
    ids = {chunk_id for chunk_id, _ in pairs}

    assert ids == {"cvs-cv-0", "cvs-cv-1"}


def test_get_chunk_embeddings_returns_empty_for_unknown_document_id(
    collection: Collection, embed_fn
) -> None:
    index_documents(collection, CV_CHUNKS, embed_fn)
    pairs = get_chunk_embeddings(collection, "cvs/nonexistent")

    assert pairs == []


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

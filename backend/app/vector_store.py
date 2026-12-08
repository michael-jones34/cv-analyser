import logging
from collections.abc import Callable
from pathlib import Path

import chromadb
from chromadb import Collection

from .document_processor import Chunk

logger = logging.getLogger(__name__)

# Type alias for an embedding function: takes a list of strings, returns a
# list of float vectors. Keeping it as a plain callable makes it easy to
# swap in a mock during testing.
EmbedFn = Callable[[list[str]], list[list[float]]]


def get_collection(chroma_path: Path, collection_name: str) -> Collection:
    """Open or create a persistent Chroma collection using cosine distance."""
    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def index_documents(
    collection: Collection,
    chunks: list[Chunk],
    embed_fn: EmbedFn,
) -> None:
    """Embed chunks and upsert them into the collection.

    Uses deterministic chunk IDs so repeated calls are idempotent.
    """
    if not chunks:
        return

    texts = [c.text for c in chunks]
    embeddings = embed_fn(texts)

    collection.upsert(
        ids=[c.id for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[
            {
                "document_type": c.document_type,
                "document_id": c.document_id,
                "section": c.section,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ],
    )
    logger.info("Indexed %d chunks into collection '%s'", len(chunks), collection.name)


def delete_by_document_id(collection: Collection, document_id: str) -> None:
    """Remove all chunks whose 'document_id' metadata matches the given value."""
    collection.delete(where={"document_id": document_id})
    logger.info(
        "Deleted chunks for document_id '%s' from collection '%s'",
        document_id,
        collection.name,
    )


def delete_stale_chunks(
    collection: Collection, document_id: str, current_ids: list[str]
) -> None:
    """Remove a document's chunks that are not among current_ids."""
    stored = collection.get(where={"document_id": document_id}, include=[])["ids"]
    stale = sorted(set(stored) - set(current_ids))
    if stale:
        collection.delete(ids=stale)
        logger.info("Deleted %d stale chunks of '%s'", len(stale), document_id)


def get_document_chunks(collection: Collection, document_id: str) -> list[dict]:
    """Return every stored chunk of a document, with its embedding, in chunk order.

    Each dict has: id, embedding, text, section, chunk_index. One read supplies
    both the vectors used for scoring and the text used to explain it.
    Returns an empty list when the document has no chunks in the collection.
    Does not call any external API.
    """
    result = collection.get(
        where={"document_id": document_id},
        include=["embeddings", "documents", "metadatas"],
    )
    if not result["ids"]:
        return []
    # Chroma may return numpy arrays; convert to plain Python lists.
    chunks = [
        {
            "id": chunk_id,
            "embedding": emb.tolist() if hasattr(emb, "tolist") else list(emb),
            "text": text,
            "section": metadata["section"],
            "chunk_index": metadata["chunk_index"],
        }
        for chunk_id, emb, text, metadata in zip(
            result["ids"],
            result["embeddings"],
            result["documents"],
            result["metadatas"],
        )
    ]
    # Chroma does not promise an order; scoring and the explanation rely on one.
    return sorted(chunks, key=lambda chunk: chunk["chunk_index"])


def query_by_embeddings(
    collection: Collection,
    embeddings: list[list[float]],
    n_results: int = 5,
    document_type_filter: str | None = None,
) -> list[list[dict]]:
    """Query the collection with multiple pre-computed embedding vectors in one call.

    Returns a list of result lists, one per input embedding, in the same order.
    Each result dict has: id, text, document_type, document_id, section,
    chunk_index, distance.

    The filtered subset count is computed once for the whole batch, avoiding
    a separate round-trip per query vector.
    """
    if not embeddings:
        return []

    where = {"document_type": document_type_filter} if document_type_filter else None

    # Count the filtered subset once; the same effective_n applies to every query.
    if where is not None:
        count = len(collection.get(where=where, include=["metadatas"])["ids"])
    else:
        count = collection.count()

    if count == 0:
        return [[] for _ in embeddings]
    effective_n = min(n_results, count)

    results = collection.query(
        query_embeddings=embeddings,
        n_results=effective_n,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    # Chroma returns column-oriented results: results["ids"][i] is the list of
    # matching chunk IDs for the i-th query vector.
    output: list[list[dict]] = []
    for i in range(len(embeddings)):
        query_results = [
            {
                "id": chunk_id,
                "text": text,
                "document_type": metadata["document_type"],
                "document_id": metadata["document_id"],
                "section": metadata["section"],
                "chunk_index": metadata["chunk_index"],
                "distance": distance,
            }
            for chunk_id, text, metadata, distance in zip(
                results["ids"][i],
                results["documents"][i],
                results["metadatas"][i],
                results["distances"][i],
            )
        ]
        output.append(query_results)
    return output


def make_openai_embed_fn(client, model: str) -> EmbedFn:
    """Return an EmbedFn that calls the OpenAI embeddings API.

    Accepts an openai.OpenAI client so the caller controls initialisation.
    """
    def embed(texts: list[str]) -> list[list[float]]:
        response = client.embeddings.create(input=texts, model=model)
        return [item.embedding for item in response.data]

    return embed

import logging
from pathlib import Path
from typing import Callable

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
                "source": c.source,
                "section": c.section,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ],
    )
    logger.info("Indexed %d chunks into collection '%s'", len(chunks), collection.name)


def delete_by_source(collection: Collection, source: str) -> None:
    """Remove all chunks whose 'source' metadata matches the given value."""
    collection.delete(where={"source": source})
    logger.info("Deleted chunks for source '%s' from collection '%s'", source, collection.name)


def retrieve(
    collection: Collection,
    query: str,
    embed_fn: EmbedFn,
    n_results: int = 5,
    source_filter: str | None = None,
) -> list[dict]:
    """Return the top-n most relevant chunks for a query.

    Each result is a dict with keys: text, source, section, chunk_index,
    distance. Lower distance means more similar (cosine distance metric).
    """
    query_embedding = embed_fn([query])[0]

    where = {"source": source_filter} if source_filter else None

    # Clamp n_results to the number of documents in the collection to avoid
    # Chroma raising an error when the collection is smaller than n_results.
    count = collection.count()
    if count == 0:
        return []
    effective_n = min(n_results, count)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=effective_n,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    # Chroma returns column-oriented results; index [0] is the first (only) query.
    return [
        {
            "text": text,
            "source": metadata["source"],
            "section": metadata["section"],
            "chunk_index": metadata["chunk_index"],
            "distance": distance,
        }
        for text, metadata, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


def make_openai_embed_fn(client, model: str) -> EmbedFn:
    """Return an EmbedFn that calls the OpenAI embeddings API.

    Accepts an openai.OpenAI client so the caller controls initialisation.
    """
    def embed(texts: list[str]) -> list[list[float]]:
        response = client.embeddings.create(input=texts, model=model)
        return [item.embedding for item in response.data]

    return embed

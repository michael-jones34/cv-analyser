import hashlib
import uuid

import chromadb
import pytest
from chromadb import Collection


def _deterministic_embed_fn(texts: list[str]) -> list[list[float]]:
    """Return normalised 4-dimensional vectors derived from each text's MD5.

    Deterministic and free of external calls. Dimension 4 keeps test data
    small; Chroma infers vector size from the first inserted vector.
    """
    result = []
    for text in texts:
        digest = hashlib.md5(text.encode()).digest()
        raw = [float(b) / 255.0 for b in digest[:4]]
        norm = sum(x * x for x in raw) ** 0.5 or 1.0
        result.append([x / norm for x in raw])
    return result


@pytest.fixture
def embed_fn():
    return _deterministic_embed_fn


@pytest.fixture
def collection() -> Collection:
    """An isolated in-memory Chroma collection for each test.

    EphemeralClient shares a process-level store, so a unique name prevents
    cross-test contamination.
    """
    client = chromadb.EphemeralClient()
    return client.get_or_create_collection(
        f"test_{uuid.uuid4().hex[:8]}",
        metadata={"hnsw:space": "cosine"},
    )

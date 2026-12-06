import hashlib
import json
import logging
from pathlib import Path

from .config import Settings
from .document_processor import load_and_chunk
from .vector_store import EmbedFn, delete_by_source, get_collection, index_documents

logger = logging.getLogger(__name__)

# Maps the source name used in chunk metadata to its filename.
DOCUMENT_SOURCES: dict[str, str] = {
    "cv": "cv.md",
    "job_description": "job_description.md",
}

_HASH_STATE_FILE = ".doc_hashes.json"


def compute_file_hash(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_file_path(chroma_path: Path) -> Path:
    return chroma_path / _HASH_STATE_FILE


def _load_stored_hashes(chroma_path: Path) -> dict[str, str]:
    path = _hash_file_path(chroma_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_hashes(chroma_path: Path, hashes: dict[str, str]) -> None:
    _hash_file_path(chroma_path).write_text(
        json.dumps(hashes, indent=2), encoding="utf-8"
    )


def run_indexing(settings: Settings, embed_fn: EmbedFn) -> dict[str, str]:
    """Check document hashes and re-index any files that have changed.

    Returns a dict mapping each source name to its outcome:
      "skipped"  — hash unchanged, no work done
      "indexed"  — successfully (re-)indexed
      "error: …" — indexing failed; stored hash not updated

    Raises FileNotFoundError before touching the vector store if any
    expected document is missing.
    """
    docs_path = settings.documents_path
    chroma_path = settings.chroma_path

    # Fail fast if any required document is absent.
    for source, filename in DOCUMENT_SOURCES.items():
        doc_path = docs_path / filename
        if not doc_path.exists():
            raise FileNotFoundError(
                f"Required document not found: {doc_path}. "
                f"Add {filename} to the documents/ directory."
            )

    stored_hashes = _load_stored_hashes(chroma_path)
    # Work from a copy so we only persist hashes for successful operations.
    pending_hashes = dict(stored_hashes)
    status: dict[str, str] = {}

    collection = get_collection(chroma_path, settings.chroma_collection_name)

    for source, filename in DOCUMENT_SOURCES.items():
        doc_path = docs_path / filename
        current_hash = compute_file_hash(doc_path)

        if stored_hashes.get(source) == current_hash:
            logger.info("Unchanged, skipping: %s", filename)
            status[source] = "skipped"
            continue

        logger.info("Changed or new, indexing: %s", filename)
        try:
            chunks = load_and_chunk(doc_path)
            delete_by_source(collection, source)
            index_documents(collection, chunks, embed_fn)
            # Only record the new hash after successful indexing.
            pending_hashes[source] = current_hash
            status[source] = "indexed"
        except Exception as exc:
            logger.error("Failed to index %s: %s", filename, exc)
            status[source] = f"error: {exc}"

    _save_hashes(chroma_path, pending_hashes)
    return status

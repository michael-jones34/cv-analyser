import hashlib
import json
import logging
from pathlib import Path

from .config import Settings
from . import document_processor as _document_processor  # live attribute access for fingerprint
from .document_processor import load_and_chunk
from .vector_store import EmbedFn, delete_by_source, get_collection, index_documents

logger = logging.getLogger(__name__)

# Maps the source name used in chunk metadata to its filename.
DOCUMENT_SOURCES: dict[str, str] = {
    "cv": "cv.md",
    "job_description": "job_description.md",
}

_HASH_STATE_FILE = ".doc_hashes.json"

# Key under which the chunker fingerprint is stored in the hash state file.
# The leading underscore distinguishes it from document source name keys.
_FINGERPRINT_KEY = "_chunker_fingerprint"


def compute_file_hash(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_chunker_fingerprint() -> str:
    """Return a fingerprint that captures the current chunking configuration.

    Combines CHUNKER_VERSION with the key parameters that determine how
    documents are split. A change to any of these values will cause
    run_indexing to re-index all documents on the next run, even if the
    source files themselves are unchanged.
    """
    content = (
        f"{_document_processor.CHUNKER_VERSION}"
        f":{_document_processor.MAX_CHUNK_CHARS}"
        f":{_document_processor.OVERLAP_CHARS}"
    )
    return hashlib.sha256(content.encode()).hexdigest()[:16]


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
      "skipped"  — hash and fingerprint both unchanged, no work done
      "indexed"  — successfully (re-)indexed
      "error: …" — indexing failed; stored hash not updated

    Re-indexing is triggered for a document when either its file hash has
    changed or the chunker fingerprint has changed. The fingerprint captures
    CHUNKER_VERSION plus MAX_CHUNK_CHARS and OVERLAP_CHARS, so changes to
    either the algorithm or its parameters are detected automatically.

    The new fingerprint is only committed to the state file when all documents
    in a fingerprint-forced run index successfully. If any fail, the old
    fingerprint is retained so the next run retries them.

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
    current_fingerprint = _compute_chunker_fingerprint()
    fingerprint_changed = stored_hashes.get(_FINGERPRINT_KEY) != current_fingerprint

    if fingerprint_changed:
        logger.info(
            "Chunker fingerprint changed (stored=%s current=%s); all documents will be re-indexed.",
            stored_hashes.get(_FINGERPRINT_KEY),
            current_fingerprint,
        )

    # Work from a copy so we only persist hashes for successful operations.
    pending_hashes = dict(stored_hashes)
    status: dict[str, str] = {}

    collection = get_collection(chroma_path, settings.chroma_collection_name)

    for source, filename in DOCUMENT_SOURCES.items():
        doc_path = docs_path / filename
        current_hash = compute_file_hash(doc_path)

        needs_indexing = fingerprint_changed or stored_hashes.get(source) != current_hash

        if not needs_indexing:
            logger.info("Unchanged, skipping: %s", filename)
            status[source] = "skipped"
            continue

        logger.info("Indexing: %s", filename)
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

    # Commit the new fingerprint only when all documents in a forced run
    # succeeded. If any failed, keep the old fingerprint so the next run
    # retries everything and eventually converges.
    if not fingerprint_changed or all(v == "indexed" for v in status.values()):
        pending_hashes[_FINGERPRINT_KEY] = current_fingerprint

    _save_hashes(chroma_path, pending_hashes)
    return status

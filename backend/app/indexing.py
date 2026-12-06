import hashlib
import json
import logging
from pathlib import Path

from .config import Settings
from . import document_processor as _document_processor  # live attribute access for fingerprint
from .document_processor import load_and_chunk
from .vector_store import EmbedFn, delete_by_document_id, get_collection, index_documents

logger = logging.getLogger(__name__)

_HASH_STATE_FILE = ".doc_hashes.json"

# Key under which the chunker fingerprint is stored in the hash state file.
# The leading underscore distinguishes it from document_id keys.
_FINGERPRINT_KEY = "_chunker_fingerprint"

# Maps each recognised subdirectory name to its document_type label.
_DIR_TO_TYPE: dict[str, str] = {
    "cvs": "cv",
    "job_descriptions": "job_description",
}


def compute_file_hash(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _compute_chunker_fingerprint(embedding_model: str) -> str:
    """Return a fingerprint that captures the current chunking and embedding configuration.

    Combines CHUNKER_VERSION, key splitting parameters, and the embedding model
    identifier. A change to any of these values will cause run_indexing to
    re-index all documents on the next run, even if the source files themselves
    are unchanged.

    The embedding model is included because stored vectors become stale when the
    model changes, even if two models happen to produce vectors with the same
    dimensions.
    """
    content = (
        f"{_document_processor.CHUNKER_VERSION}"
        f":{_document_processor.MAX_CHUNK_CHARS}"
        f":{_document_processor.OVERLAP_CHARS}"
        f":{embedding_model}"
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


def _discover_documents(documents_path: Path) -> dict[str, tuple[str, Path]]:
    """Discover Markdown files in cvs/ and job_descriptions/ subdirectories.

    Returns a dict mapping document_id to (document_type, path). Files outside
    the two recognised directories are ignored. An empty directory is valid.

    document_id is the path relative to documents_path, without the .md
    extension and with POSIX separators, e.g. "cvs/daniel_mercer_cv".
    """
    result: dict[str, tuple[str, Path]] = {}
    for dir_name, doc_type in _DIR_TO_TYPE.items():
        subdir = documents_path / dir_name
        if not subdir.is_dir():
            continue
        for path in sorted(subdir.glob("*.md")):
            doc_id = f"{dir_name}/{path.stem}"
            result[doc_id] = (doc_type, path)
    return result


def run_indexing(settings: Settings, embed_fn: EmbedFn) -> dict[str, str]:
    """Discover documents, then check hashes and re-index any that have changed.

    Returns a dict mapping each document_id to its outcome:
      "skipped"  — hash and fingerprint both unchanged, no work done
      "indexed"  — successfully (re-)indexed
      "deleted"  — file removed from disk; chunks deleted from Chroma
      "error: …" — indexing failed; stored hash not updated

    Re-indexing is triggered for a document when either its file hash has
    changed or the chunker fingerprint has changed. The fingerprint captures
    CHUNKER_VERSION plus MAX_CHUNK_CHARS and OVERLAP_CHARS, so changes to
    either the algorithm or its parameters are detected automatically.

    The new fingerprint is only committed to the state file when no errors
    occurred. If any indexing operation fails, the old fingerprint is retained
    so the next run retries everything and eventually converges.

    NOTE: This implementation is not compatible with the previous hash state
    format, which used bare source names ("cv", "job_description") as keys.
    If an existing chroma_db/ contains data indexed by the old code, delete
    chroma_db/ entirely before the first run to ensure a clean re-index.
    """
    docs_path = settings.documents_path
    chroma_path = settings.chroma_path

    discovered = _discover_documents(docs_path)

    stored_hashes = _load_stored_hashes(chroma_path)
    current_fingerprint = _compute_chunker_fingerprint(settings.embedding_model)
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

    # Remove documents that have been deleted from disk.
    stored_doc_ids = {k for k in stored_hashes if not k.startswith("_")}
    for doc_id in sorted(stored_doc_ids - discovered.keys()):
        logger.info("Document removed from disk, deleting from index: %s", doc_id)
        delete_by_document_id(collection, doc_id)
        del pending_hashes[doc_id]
        status[doc_id] = "deleted"

    # Index new or changed documents.
    for doc_id, (doc_type, path) in discovered.items():
        current_hash = compute_file_hash(path)
        needs_indexing = fingerprint_changed or stored_hashes.get(doc_id) != current_hash

        if not needs_indexing:
            logger.info("Unchanged, skipping: %s", path.name)
            status[doc_id] = "skipped"
            continue

        logger.info("Indexing: %s (%s)", path.name, doc_id)
        try:
            chunks = load_and_chunk(path, doc_type, doc_id)
            delete_by_document_id(collection, doc_id)
            index_documents(collection, chunks, embed_fn)
            pending_hashes[doc_id] = current_hash
            status[doc_id] = "indexed"
        except Exception as exc:
            logger.error("Failed to index %s: %s", path.name, exc)
            status[doc_id] = f"error: {exc}"

    # Commit the new fingerprint only when no indexing errors occurred.
    # If any failed, keep the old fingerprint so the next run retries them.
    any_errors = any(v.startswith("error:") for v in status.values())
    if not fingerprint_changed or not any_errors:
        pending_hashes[_FINGERPRINT_KEY] = current_fingerprint

    _save_hashes(chroma_path, pending_hashes)
    return status

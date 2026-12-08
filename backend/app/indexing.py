import hashlib
import json
import logging
from pathlib import Path

from . import document_processor
from .config import Settings
from .vector_store import (
    EmbedFn,
    delete_by_document_id,
    delete_stale_chunks,
    get_collection,
    index_documents,
)

logger = logging.getLogger(__name__)

_HASH_STATE_FILE = ".doc_hashes.json"

# Key under which the indexing fingerprint is stored in the hash state file.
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


def _compute_indexing_fingerprint(embedding_model: str, collection_name: str) -> str:
    """Return a fingerprint of the configuration the stored index was built with.

    Combines CHUNKER_VERSION, MAX_CHUNK_CHARS, OVERLAP_CHARS, the embedding model
    and the collection name. A change to any of them re-indexes all documents:
    stored vectors are stale under another chunker or model, and another
    collection does not hold them.
    """
    content = (
        f"{document_processor.CHUNKER_VERSION}"
        f":{document_processor.MAX_CHUNK_CHARS}"
        f":{document_processor.OVERLAP_CHARS}"
        f":{embedding_model}"
        f":{collection_name}"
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


def discover_documents(documents_path: Path) -> dict[str, tuple[str, Path]]:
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

    Re-indexing is triggered for a document when either its file hash or the
    indexing fingerprint has changed (see _compute_indexing_fingerprint).

    A document's new chunks are embedded and written before its leftover chunks
    are removed. Not transactional: if chunking or embedding fails, the previous
    chunks are kept; a failure while writing or removing can leave a mix of old
    and new chunks. Either way its stored hash is not updated, so it is retried
    on the next run.

    The new fingerprint is only committed to the state file when no errors
    occurred. If any indexing operation fails, the old fingerprint is retained
    so the next run retries everything and eventually converges.
    """
    docs_path = settings.documents_path
    chroma_path = settings.chroma_path

    discovered = discover_documents(docs_path)

    stored_hashes = _load_stored_hashes(chroma_path)
    current_fingerprint = _compute_indexing_fingerprint(
        settings.embedding_model, settings.chroma_collection_name
    )
    fingerprint_changed = stored_hashes.get(_FINGERPRINT_KEY) != current_fingerprint

    if fingerprint_changed:
        logger.info(
            "Indexing fingerprint changed (stored=%s current=%s); all documents will be re-indexed.",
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
            chunks = document_processor.load_and_chunk(path, doc_type, doc_id)
            # Embeds before writing anything; only then are leftovers removed.
            index_documents(collection, chunks, embed_fn)
            delete_stale_chunks(collection, doc_id, [chunk.id for chunk in chunks])
            pending_hashes[doc_id] = current_hash
            status[doc_id] = "indexed"
        except Exception as exc:
            # Deliberately broad: whatever goes wrong with one document is
            # reported, and the others are still processed.
            logger.exception("Failed to index %s", path.name)
            status[doc_id] = f"error: {exc}"

    # Commit the new fingerprint only when no indexing errors occurred.
    # If any failed, keep the old fingerprint so the next run retries them.
    any_errors = any(v.startswith("error:") for v in status.values())
    if not fingerprint_changed or not any_errors:
        pending_hashes[_FINGERPRINT_KEY] = current_fingerprint

    _save_hashes(chroma_path, pending_hashes)
    return status

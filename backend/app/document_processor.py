import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Increment this string whenever the chunking algorithm changes in a way that
# would make existing indexed chunks stale (e.g. new splitting strategy, changed
# heading hierarchy logic). Changing MAX_CHUNK_CHARS or OVERLAP_CHARS also
# triggers re-indexing automatically via the fingerprint, so a version bump is
# only needed for algorithmic changes that those parameters do not capture.
CHUNKER_VERSION = "1"

# Maximum characters per chunk before splitting further.
MAX_CHUNK_CHARS = 800
# Overlap between consecutive sub-chunks of the same section.
OVERLAP_CHARS = 100


@dataclass
class Chunk:
    id: str
    text: str
    document_type: str  # "cv" or "job_description"
    document_id: str    # relative path without extension, e.g. "cvs/daniel_mercer_cv"
    section: str
    chunk_index: int


def load_and_chunk(path: Path, document_type: str, document_id: str) -> list[Chunk]:
    """Load a Markdown file and split it into chunks with metadata.

    document_type and document_id are supplied by the caller (indexing.py)
    rather than derived from the path, so multiple files of the same type
    each get a stable, unique identity.
    """
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    text = path.read_text(encoding="utf-8")
    id_prefix = document_id.replace("/", "-")

    sections = _split_into_sections(text)
    chunks: list[Chunk] = []

    for hierarchy_path, heading_prefix, body in sections:
        for body_part in _split_section(body):
            idx = len(chunks)
            full_text = f"{heading_prefix}\n\n{body_part}" if heading_prefix else body_part
            chunks.append(
                Chunk(
                    id=f"{id_prefix}-{idx}",
                    text=full_text,
                    document_type=document_type,
                    document_id=document_id,
                    section=hierarchy_path,
                    chunk_index=idx,
                )
            )

    logger.info("Produced %d chunks from %s", len(chunks), path.name)
    return chunks


def _split_into_sections(text: str) -> list[tuple[str, str, str]]:
    """Split Markdown text at heading boundaries (levels 1–6).

    Returns a list of (hierarchy_path, heading_prefix, body) tuples:
      - hierarchy_path: full active heading hierarchy joined by " > ", used as
        section metadata.
      - heading_prefix: reconstructed heading lines from the active stack,
        prepended to each chunk so retrieved text is self-contained.
      - body: section body text, excluding the heading lines themselves.

    Heading-only sections (body is empty) are skipped. Their headings are
    retained in the active hierarchy stack for subsequent sections.
    """
    heading_re = re.compile(r"^(#{1,6})\s+(.+)", re.MULTILINE)
    matches = list(heading_re.finditer(text))

    if not matches:
        stripped = text.strip()
        return [("", "", stripped)] if stripped else []

    sections: list[tuple[str, str, str]] = []

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("", "", preamble))

    # Active heading stack: list of (level, heading_text).
    heading_stack: list[tuple[int, str]] = []

    for i, match in enumerate(matches):
        level = len(match.group(1))
        heading_text = match.group(2).strip()

        # Drop entries at this level or deeper, then push the current heading.
        heading_stack = [(l, h) for l, h in heading_stack if l < level]
        heading_stack.append((level, heading_text))

        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()

        # Skip sections that contain only whitespace — their heading is already
        # on the stack and will appear as an ancestor of subsequent sections.
        if not body:
            continue

        hierarchy_path = " > ".join(h for _, h in heading_stack)
        heading_prefix = "\n".join(f"{'#' * l} {h}" for l, h in heading_stack)

        sections.append((hierarchy_path, heading_prefix, body))

    return sections


def _split_section(text: str) -> list[str]:
    """Split a body into sub-chunks when it exceeds MAX_CHUNK_CHARS.

    Consecutive sub-chunks overlap by OVERLAP_CHARS characters so context
    is not lost at boundaries.
    """
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]

    sub_chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + MAX_CHUNK_CHARS
        sub_chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - OVERLAP_CHARS

    return sub_chunks

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# Maximum characters per chunk before splitting further.
MAX_CHUNK_CHARS = 800
# Overlap between consecutive sub-chunks of the same section.
OVERLAP_CHARS = 100


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    section: str
    chunk_index: int


def load_and_chunk(path: Path) -> list[Chunk]:
    """Load a Markdown file and split it into chunks with metadata."""
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    text = path.read_text(encoding="utf-8")
    source = path.stem  # filename without extension, e.g. "cv"

    sections = _split_into_sections(text)
    chunks: list[Chunk] = []

    for section_heading, section_text in sections:
        for sub_text in _split_section(section_text):
            idx = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{source}-{idx}",
                    text=sub_text,
                    source=source,
                    section=section_heading,
                    chunk_index=idx,
                )
            )

    logger.info("Produced %d chunks from %s", len(chunks), path.name)
    return chunks


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown text at heading boundaries (levels 1–3).

    Returns a list of (heading_text, section_text) pairs. Text appearing
    before the first heading is returned as a ("", ...) preamble entry.
    The heading line is included in section_text so retrieved chunks are
    self-contained.
    """
    heading_re = re.compile(r"^(#{1,3})\s+(.+)", re.MULTILINE)
    matches = list(heading_re.finditer(text))

    if not matches:
        stripped = text.strip()
        return [("", stripped)] if stripped else []

    sections: list[tuple[str, str]] = []

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("", preamble))

    for i, match in enumerate(matches):
        heading = match.group(2).strip()
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        # Keep the heading line in the text for retrieval context.
        section_text = f"{match.group(0)}\n\n{body}".strip() if body else match.group(0).strip()
        sections.append((heading, section_text))

    return sections


def _split_section(text: str) -> list[str]:
    """Split a section into sub-chunks when it exceeds MAX_CHUNK_CHARS.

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

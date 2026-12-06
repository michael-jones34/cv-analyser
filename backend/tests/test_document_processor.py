from pathlib import Path

import pytest

from app.document_processor import (
    MAX_CHUNK_CHARS,
    OVERLAP_CHARS,
    Chunk,
    load_and_chunk,
    _split_into_sections,
    _split_section,
)

SIMPLE_DOC = """\
# Jane Smith

## Summary

Experienced software engineer with a passion for distributed systems.

## Experience

### Acme Corp (2020–2024)

Led backend development for a high-throughput data pipeline.

### Beta Ltd (2018–2020)

Developed REST APIs in Python and Go.

## Skills

Python, Go, Kubernetes, PostgreSQL.
"""


def test_chunks_have_required_metadata_fields(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc)

    assert chunks, "Expected at least one chunk"
    for chunk in chunks:
        assert isinstance(chunk, Chunk)
        assert chunk.id.startswith("cv-")
        assert chunk.source == "cv"
        assert isinstance(chunk.section, str)
        assert chunk.text.strip()


def test_chunk_indices_are_sequential(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc)
    indices = [c.chunk_index for c in chunks]

    assert indices == list(range(len(chunks)))


def test_ids_are_unique(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc)
    ids = [c.id for c in chunks]

    assert len(ids) == len(set(ids))


def test_section_heading_captured(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc)
    sections = {c.section for c in chunks}

    assert "Summary" in sections
    assert "Experience" in sections
    assert "Skills" in sections


def test_heading_line_included_in_chunk_text(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc)
    # Every chunk that belongs to a named section should contain its heading.
    for chunk in chunks:
        if chunk.section:
            assert chunk.section in chunk.text


def test_long_section_produces_multiple_chunks(tmp_path: Path) -> None:
    long_body = "x " * 500  # well over MAX_CHUNK_CHARS
    doc_text = f"# Doc\n\n## Big Section\n\n{long_body}"
    doc = tmp_path / "cv.md"
    doc.write_text(doc_text, encoding="utf-8")

    chunks = load_and_chunk(doc)
    big_section_chunks = [c for c in chunks if c.section == "Big Section"]

    assert len(big_section_chunks) > 1


def test_long_section_chunks_overlap(tmp_path: Path) -> None:
    long_body = "a" * (MAX_CHUNK_CHARS * 2)
    doc = tmp_path / "cv.md"
    doc.write_text(f"# Doc\n\n## S\n\n{long_body}", encoding="utf-8")

    chunks = load_and_chunk(doc)
    sub = [c for c in chunks if c.section == "S"]

    assert len(sub) >= 2
    # The tail of chunk n should appear at the head of chunk n+1.
    tail = sub[0].text[-OVERLAP_CHARS:]
    assert sub[1].text.startswith(tail)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.md"):
        load_and_chunk(tmp_path / "missing.md")


def test_document_with_no_headings(tmp_path: Path) -> None:
    doc = tmp_path / "job_description.md"
    doc.write_text("Plain text with no headings.", encoding="utf-8")

    chunks = load_and_chunk(doc)

    assert len(chunks) == 1
    assert chunks[0].section == ""
    assert chunks[0].source == "job_description"


def test_source_derived_from_filename(tmp_path: Path) -> None:
    doc = tmp_path / "job_description.md"
    doc.write_text("# Role\n\n## Requirements\n\nSomething.", encoding="utf-8")

    chunks = load_and_chunk(doc)

    assert all(c.source == "job_description" for c in chunks)


def test_split_section_returns_single_chunk_when_short() -> None:
    text = "Short text."
    assert _split_section(text) == [text]


def test_split_section_respects_max_chunk_chars() -> None:
    text = "a" * (MAX_CHUNK_CHARS * 3)
    sub_chunks = _split_section(text)

    assert all(len(c) <= MAX_CHUNK_CHARS for c in sub_chunks)
    assert len(sub_chunks) > 1

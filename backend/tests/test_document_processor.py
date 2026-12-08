from pathlib import Path

import pytest

from app.document_processor import (
    MAX_CHUNK_CHARS,
    OVERLAP_CHARS,
    Chunk,
    _split_section,
    load_and_chunk,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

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

# Document with multiple levels of nesting and heading-only parent sections.
HIERARCHICAL_DOC = """\
# Professional Experience

## Employment History

### Northbridge Technology Group

#### Senior Management Accountant

Led a team of five accountants and managed quarterly reporting.

#### Management Accountant

Supported month-end close processes and variance analysis.

## Education

### University of Example

Studied accounting and finance.
"""

# Document that tests level demotion (going back up the heading hierarchy).
CONSECUTIVE_HEADINGS_DOC = """\
# Document

## Section A

### Subsection A1

Content of subsection A1.

## Section B

Content of section B directly.
"""


# ---------------------------------------------------------------------------
# Core metadata and structure
# ---------------------------------------------------------------------------

def test_chunks_have_required_metadata_fields(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")

    assert chunks, "Expected at least one chunk"
    for chunk in chunks:
        assert isinstance(chunk, Chunk)
        assert chunk.id.startswith("cvs-cv-")
        assert chunk.document_type == "cv"
        assert chunk.document_id == "cvs/cv"
        assert isinstance(chunk.section, str)
        assert chunk.text.strip()


def test_chunk_indices_are_sequential(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    indices = [c.chunk_index for c in chunks]

    assert indices == list(range(len(chunks)))


def test_ids_are_unique(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    ids = [c.id for c in chunks]

    assert len(ids) == len(set(ids))


def test_id_prefix_uses_document_id(tmp_path: Path) -> None:
    """Chunk IDs must be prefixed with the document_id (slashes replaced by hyphens)."""
    doc = tmp_path / "daniel_mercer_cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(
        doc, document_type="cv", document_id="cvs/daniel_mercer_cv"
    )

    assert all(c.id.startswith("cvs-daniel_mercer_cv-") for c in chunks)


def test_section_heading_captured(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    sections = {c.section for c in chunks}

    # With hierarchy, "Experience" only appears as part of deeper paths;
    # check that each term appears somewhere in the section strings.
    assert any("Summary" in s for s in sections)
    assert any("Experience" in s for s in sections)
    assert any("Skills" in s for s in sections)


def test_heading_line_included_in_chunk_text(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(SIMPLE_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    for chunk in chunks:
        if chunk.section:
            # Every heading in the hierarchy path should appear in the chunk text.
            for part in chunk.section.split(" > "):
                assert part in chunk.text, (
                    f"Expected '{part}' in chunk text for section '{chunk.section}'"
                )


# ---------------------------------------------------------------------------
# Heading hierarchy
# ---------------------------------------------------------------------------

def test_section_metadata_has_full_hierarchy(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(HIERARCHICAL_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    sections = {c.section for c in chunks}

    expected = (
        "Professional Experience > Employment History"
        " > Northbridge Technology Group > Senior Management Accountant"
    )
    assert expected in sections


def test_chunk_text_includes_all_ancestor_heading_lines(tmp_path: Path) -> None:
    doc = tmp_path / "cv.md"
    doc.write_text(HIERARCHICAL_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    for chunk in chunks:
        for part in chunk.section.split(" > "):
            assert part in chunk.text, (
                f"Ancestor heading '{part}' missing from chunk text "
                f"(section='{chunk.section}')"
            )


def test_heading_only_section_produces_no_chunk(tmp_path: Path) -> None:
    """A heading immediately followed by a child heading must not become a chunk."""
    doc_text = (
        "# Doc\n\n"
        "## Employment History\n\n"
        "### Senior Accountant\n\n"
        "Led monthly reporting."
    )
    doc = tmp_path / "cv.md"
    doc.write_text(doc_text, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    sections = {c.section for c in chunks}

    # Employment History alone has no body — must not appear as a leaf section.
    assert "Doc > Employment History" not in sections
    # Its content should be accessible through the full hierarchy.
    assert "Doc > Employment History > Senior Accountant" in sections


def test_heading_level_demotion_clears_deeper_headings(tmp_path: Path) -> None:
    """Returning to a higher heading level must drop any deeper heading levels."""
    doc = tmp_path / "cv.md"
    doc.write_text(CONSECUTIVE_HEADINGS_DOC, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    sections = {c.section for c in chunks}

    # Section B is at level 2; it must not carry Section A's child.
    assert "Document > Section B" in sections
    assert not any("Subsection A1" in s and "Section B" in s for s in sections)


def test_all_subchunks_of_long_section_carry_hierarchy(tmp_path: Path) -> None:
    """All sub-chunks produced by splitting a long section must include the full
    heading hierarchy in their text."""
    long_body = "y " * 600  # over MAX_CHUNK_CHARS
    doc_text = (
        "# Professional Experience\n\n"
        "## Employment History\n\n"
        f"### Role\n\n{long_body}"
    )
    doc = tmp_path / "cv.md"
    doc.write_text(doc_text, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    expected_section = "Professional Experience > Employment History > Role"
    role_chunks = [c for c in chunks if c.section == expected_section]

    assert len(role_chunks) > 1, "Expected the long section to be split"
    for chunk in role_chunks:
        assert "Professional Experience" in chunk.text
        assert "Employment History" in chunk.text
        assert "Role" in chunk.text


# ---------------------------------------------------------------------------
# Long-section splitting and overlap
# ---------------------------------------------------------------------------

def test_long_section_produces_multiple_chunks(tmp_path: Path) -> None:
    long_body = "x " * 500  # well over MAX_CHUNK_CHARS
    doc_text = f"# Doc\n\n## Big Section\n\n{long_body}"
    doc = tmp_path / "cv.md"
    doc.write_text(doc_text, encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    big_section_chunks = [c for c in chunks if "Big Section" in c.section]

    assert len(big_section_chunks) > 1


def test_long_section_chunks_overlap(tmp_path: Path) -> None:
    long_body = "a" * (MAX_CHUNK_CHARS * 2)
    doc = tmp_path / "cv.md"
    doc.write_text(f"# Doc\n\n## S\n\n{long_body}", encoding="utf-8")

    chunks = load_and_chunk(doc, document_type="cv", document_id="cvs/cv")
    sub = [c for c in chunks if c.section == "Doc > S"]

    assert len(sub) >= 2
    # Strip the shared heading prefix to isolate the body, then check overlap.
    # The heading prefix ends at the first blank line ("\n\n").
    body_0 = sub[0].text.split("\n\n", 1)[1]
    body_1 = sub[1].text.split("\n\n", 1)[1]
    assert body_1.startswith(body_0[-OVERLAP_CHARS:])


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.md"):
        load_and_chunk(
            tmp_path / "missing.md",
            document_type="cv",
            document_id="cvs/missing",
        )


def test_document_with_no_headings(tmp_path: Path) -> None:
    doc = tmp_path / "job_description.md"
    doc.write_text("Plain text with no headings.", encoding="utf-8")

    chunks = load_and_chunk(
        doc,
        document_type="job_description",
        document_id="job_descriptions/job_description",
    )

    assert len(chunks) == 1
    assert chunks[0].section == ""
    assert chunks[0].document_type == "job_description"
    assert chunks[0].document_id == "job_descriptions/job_description"


def test_document_type_and_id_from_parameters(tmp_path: Path) -> None:
    """document_type and document_id are taken from parameters, not derived from the path."""
    doc = tmp_path / "some_file.md"
    doc.write_text("# Role\n\n## Requirements\n\nSomething.", encoding="utf-8")

    chunks = load_and_chunk(
        doc,
        document_type="job_description",
        document_id="job_descriptions/some_file",
    )

    assert all(c.document_type == "job_description" for c in chunks)
    assert all(c.document_id == "job_descriptions/some_file" for c in chunks)


# ---------------------------------------------------------------------------
# _split_section unit tests
# ---------------------------------------------------------------------------

def test_split_section_returns_single_chunk_when_short() -> None:
    text = "Short text."
    assert _split_section(text) == [text]


def test_split_section_respects_max_chunk_chars() -> None:
    text = "a" * (MAX_CHUNK_CHARS * 3)
    sub_chunks = _split_section(text)

    assert all(len(c) <= MAX_CHUNK_CHARS for c in sub_chunks)
    assert len(sub_chunks) > 1

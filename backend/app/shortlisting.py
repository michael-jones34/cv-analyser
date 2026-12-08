import logging
from dataclasses import dataclass, field

from chromadb import Collection

from .vector_store import get_document_chunks, query_by_embeddings

logger = logging.getLogger(__name__)


@dataclass
class MatchDetail:
    """The best-matching JD chunk found for a single CV chunk query."""
    cv_chunk_id: str
    jd_chunk_id: str
    distance: float       # original cosine distance from Chroma
    similarity: float     # max(0.0, 1.0 - distance) — the contribution used in scoring
    jd_section: str
    jd_text: str


@dataclass
class ShortlistEntry:
    """A ranked job description with its aggregated relevance score."""
    document_id: str
    score: float          # sum(best similarities) / total CV chunks
    matches: list[MatchDetail] = field(default_factory=list)
    # matches contains one entry per CV chunk where this JD appeared in
    # the top-N results; CV chunks that did not retrieve this JD contribute
    # zero implicitly and are not represented here.


@dataclass
class CvChunk:
    """A CV chunk that took part in scoring."""
    chunk_id: str
    chunk_index: int
    section: str
    text: str


@dataclass
class Shortlist:
    """The ranking together with every CV chunk it was calculated from."""
    cv_chunks: list[CvChunk]  # in scoring order; its length is the score divisor
    entries: list[ShortlistEntry]


def _aggregate_scores(
    cv_chunk_ids: list[str],
    per_chunk_results: list[list[dict]],
) -> list[ShortlistEntry]:
    """Pure aggregation logic — no Chroma calls. Independently testable.

    cv_chunk_ids[i] is the chunk ID corresponding to per_chunk_results[i].
    Each result dict must have: id (JD chunk ID), document_id, distance,
    section, text.

    For each CV chunk's results:
      - Group by JD document_id.
      - Keep only the best-matching JD chunk (highest similarity) per JD.
      - Clip similarity: max(0.0, 1.0 - distance).

    Final score = sum(best similarities across all CV chunks) / len(cv_chunk_ids).
    Averaging by the total number of CV chunks (not just those that matched)
    rewards both coverage and match strength without inflating scores for long CVs.

    Returns ShortlistEntry list sorted descending by score. document_id breaks
    ties deterministically, so ordering is stable when scores are equal.
    Only JDs that appeared in at least one query's results are returned.
    """
    # accumulated[jd_id] = list of best MatchDetail entries, one per CV chunk
    accumulated: dict[str, list[MatchDetail]] = {}

    for cv_chunk_id, results in zip(cv_chunk_ids, per_chunk_results):
        # Find the best-matching JD chunk per JD for this CV chunk.
        best_per_jd: dict[str, MatchDetail] = {}
        for result in results:
            jd_id = result["document_id"]
            similarity = max(0.0, 1.0 - result["distance"])
            current_best = best_per_jd.get(jd_id)
            if current_best is None or similarity > current_best.similarity:
                best_per_jd[jd_id] = MatchDetail(
                    cv_chunk_id=cv_chunk_id,
                    jd_chunk_id=result["id"],
                    distance=result["distance"],
                    similarity=similarity,
                    jd_section=result["section"],
                    jd_text=result["text"],
                )

        for jd_id, match in best_per_jd.items():
            if jd_id not in accumulated:
                accumulated[jd_id] = []
            accumulated[jd_id].append(match)

    total_cv_chunks = len(cv_chunk_ids)
    entries: list[ShortlistEntry] = []
    for jd_id, matches in accumulated.items():
        score = sum(m.similarity for m in matches) / total_cv_chunks
        entries.append(ShortlistEntry(
            document_id=jd_id,
            score=score,
            matches=matches,
        ))

    # Sort descending by score; document_id breaks ties deterministically.
    entries.sort(key=lambda e: (-e.score, e.document_id))
    return entries


def build_shortlist(
    collection: Collection,
    cv_document_id: str,
    n_jd_results: int = 5,
) -> Shortlist:
    """Rank all indexed job descriptions by semantic similarity to a CV.

    Retrieves the CV's stored chunk embeddings directly from Chroma — no
    embedding API calls are made. All CV chunk embeddings are sent to Chroma
    in a single batch query filtered to document_type="job_description".

    Entries are sorted descending by score. They are empty when the CV has no
    chunks in the collection or no JDs are indexed.
    """
    cv_chunks = get_document_chunks(collection, cv_document_id)
    if not cv_chunks:
        logger.info("No chunks found for CV '%s'; returning empty shortlist.", cv_document_id)
        return Shortlist(cv_chunks=[], entries=[])

    cv_chunk_ids = [chunk["id"] for chunk in cv_chunks]
    cv_embeddings = [chunk["embedding"] for chunk in cv_chunks]

    logger.info(
        "Shortlisting: querying %d CV chunk embeddings against JDs in '%s'.",
        len(cv_chunk_ids),
        collection.name,
    )

    per_chunk_results = query_by_embeddings(
        collection,
        cv_embeddings,
        n_results=n_jd_results,
        document_type_filter="job_description",
    )

    entries = _aggregate_scores(cv_chunk_ids, per_chunk_results)
    logger.info(
        "Shortlisting complete: %d JDs ranked for CV '%s'.",
        len(entries),
        cv_document_id,
    )
    return Shortlist(
        cv_chunks=[
            CvChunk(
                chunk_id=chunk["id"],
                chunk_index=chunk["chunk_index"],
                section=chunk["section"],
                text=chunk["text"],
            )
            for chunk in cv_chunks
        ],
        entries=entries,
    )


def rank_jobs_for_cv(
    collection: Collection,
    cv_document_id: str,
    n_jd_results: int = 5,
) -> list[ShortlistEntry]:
    """Return only the ranked entries of build_shortlist."""
    return build_shortlist(collection, cv_document_id, n_jd_results).entries

# Manual tests to run to check and debug ingestion, indexing and retrieval behaviour.
# Requires Markdown files in documents/cvs/ and documents/job_descriptions/,
# and a valid OpenAI API key in backend/.env.
#
# NOTE: If upgrading from an earlier version that stored chunks with a "source"
# metadata field, delete chroma_db/ before running to force a clean re-index.

from app.config import Settings
from app.indexing import run_indexing
from app.shortlisting import rank_jobs_for_cv
from app.vector_store import get_collection, make_openai_embed_fn, retrieve
from openai import OpenAI

settings = Settings()
client = OpenAI(api_key=settings.openai_api_key)
embed_fn = make_openai_embed_fn(client, settings.embedding_model)

print("=== First indexing run ===")
print(run_indexing(settings, embed_fn))

embedding_calls = [0]


def counting_embed_fn(*args, **kwargs):
    embedding_calls[0] += 1
    return embed_fn(*args, **kwargs)


print("\n=== Second indexing run (should skip unchanged documents) ===")
print(run_indexing(settings, counting_embed_fn))
print(f"Embedding function calls: {embedding_calls[0]}")

collection = get_collection(
    settings.chroma_path,
    settings.chroma_collection_name,
)

all_chunks = collection.get(
    include=["documents", "metadatas"],
)

print(f"\n=== All indexed chunks ({collection.count()} total) ===")
for chunk_id, document, metadata in zip(
    all_chunks["ids"], all_chunks["documents"], all_chunks["metadatas"]
):
    print(f"\n--- {chunk_id} | {metadata} ---")
    print(document)

print("\n=== Chunk counts by document_type ===")
for doc_type in ["cv", "job_description"]:
    result = collection.get(
        where={"document_type": doc_type},
        include=["metadatas"],
    )
    print(f"  {doc_type}: {len(result['ids'])}")

print("\n=== Chunk counts by document_id ===")
all_meta = collection.get(include=["metadatas"])["metadatas"]
doc_id_counts: dict[str, int] = {}
for m in all_meta:
    doc_id_counts[m["document_id"]] = doc_id_counts.get(m["document_id"], 0) + 1
for doc_id, count in sorted(doc_id_counts.items()):
    print(f"  {doc_id}: {count}")

# General queries across all documents.
general_queries = [
    "Has the candidate finished all of their exams?",
    "What qualifications and professional certifications does the candidate hold?",
    "What background does the candidate have?",
]

print("\n=== Retrieval across all documents ===")
for query in general_queries:
    print(f"\nQUERY: {query}")
    results = retrieve(collection, query, embed_fn)
    for r in results:
        print("\n")
        print(
            f"  Distance: {r['distance']:.4f} | "
            f"Type: {r['document_type']} | "
            f"ID: {r['document_id']} | "
            f"Section: {r['section']}"
        )
        print(f"  {r['text'][:200]}")

# Retrieval across all job descriptions.
print("\n=== Retrieval filtered to all job descriptions ===")
jd_query = "What technical skills are required?"
print(f"QUERY: {jd_query}")
jd_results = retrieve(
    collection, jd_query, embed_fn, n_results=5, document_type_filter="job_description"
)
for r in jd_results:
    print("\n")
    print(
        f"  Distance: {r['distance']:.4f} | "
        f"ID: {r['document_id']} | "
        f"Section: {r['section']}"
    )
    print(f"  {r['text'][:200]}")

# Retrieval filtered to a single job description — uses the first discovered JD.
jd_meta = collection.get(
    where={"document_type": "job_description"},
    include=["metadatas"],
)
if jd_meta["ids"]:
    first_jd_id = jd_meta["metadatas"][0]["document_id"]
    print(f"\n=== Retrieval filtered to individual document: {first_jd_id} ===")
    jd_query = "What experience and skills does this role require?"
    print(f"QUERY: {jd_query}")
    jd_results = retrieve(
        collection, jd_query, embed_fn, n_results=5, document_id_filter=first_jd_id
    )
    for r in jd_results:
        print("\n")
        print(
            f"  Distance: {r['distance']:.4f} | "
            f"Section: {r['section']}"
        )
        print(f"  {r['text'][:200]}")
else:
    print("\nNo job description documents found — skipping individual document retrieval.")

# Retrieval filtered to a single document — uses the first discovered CV.
cv_meta = collection.get(where={"document_type": "cv"}, include=["metadatas"])
if cv_meta["ids"]:
    first_cv_id = cv_meta["metadatas"][0]["document_id"]
    print(f"\n=== Retrieval filtered to individual document: {first_cv_id} ===")
    cv_query = "What is the candidate's most recent role?"
    print(f"QUERY: {cv_query}")
    cv_results = retrieve(
        collection, cv_query, embed_fn, n_results=5, document_id_filter=first_cv_id
    )
    for r in cv_results:
        print("\n")
        print(
            f"  Distance: {r['distance']:.4f} | "
            f"Section: {r['section']}"
        )
        print(f"  {r['text'][:200]}")
else:
    print("\nNo CV documents found — skipping individual document retrieval.")

# ---------------------------------------------------------------------------
# Job shortlisting
# ---------------------------------------------------------------------------
cv_meta = collection.get(where={"document_type": "cv"}, include=["metadatas"])
if cv_meta["ids"]:
    shortlist_cv_id = cv_meta["metadatas"][0]["document_id"]
    print(f"\n=== Job shortlist for CV: {shortlist_cv_id} ===")

    shortlist = rank_jobs_for_cv(collection, shortlist_cv_id)

    if not shortlist:
        print("  No job descriptions could be ranked (none indexed, or no matches found).")
    else:
        for rank, entry in enumerate(shortlist, start=1):
            print(f"\n  #{rank}  {entry.document_id}  (score: {entry.score:.4f})")
            print(f"       Contributing CV chunks: {len(entry.matches)}")
            for match in entry.matches:
                print(
                    f"       CV chunk: {match.cv_chunk_id}"
                    f"  →  JD chunk: {match.jd_chunk_id}"
                    f"  |  distance: {match.distance:.4f}"
                    f"  |  similarity: {match.similarity:.4f}"
                )
else:
    print("\n=== Job shortlist ===")
    print("  No CV documents found — skipping shortlisting.")

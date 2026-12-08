# Manual check of the indexing, embedding and retrieval pipeline. It does not
# exercise the HTTP API or the conversation, and is not part of the test suite.
#
# Run from backend/:  uv run python -m scripts.smoke_test
#
# It uses the configured Chroma database and can change it by indexing, and makes
# real OpenAI embedding calls (for the queries, and for any indexing needed).
# Requires Markdown files in documents/cvs/ and documents/job_descriptions/,
# and a valid OpenAI API key in backend/.env.

from openai import OpenAI

from app.config import Settings
from app.indexing import run_indexing
from app.shortlisting import build_shortlist
from app.vector_store import get_collection, make_openai_embed_fn, query_by_embeddings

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
    results = query_by_embeddings(collection, embed_fn([query]))[0]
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
jd_results = query_by_embeddings(
    collection, embed_fn([jd_query]), document_type_filter="job_description"
)[0]
for r in jd_results:
    print("\n")
    print(
        f"  Distance: {r['distance']:.4f} | "
        f"ID: {r['document_id']} | "
        f"Section: {r['section']}"
    )
    print(f"  {r['text'][:200]}")

# ---------------------------------------------------------------------------
# Job shortlisting
# ---------------------------------------------------------------------------
cv_meta = collection.get(where={"document_type": "cv"}, include=["metadatas"])
if cv_meta["ids"]:
    shortlist_cv_id = cv_meta["metadatas"][0]["document_id"]
    print(f"\n=== Job shortlist for CV: {shortlist_cv_id} ===")

    shortlist = build_shortlist(collection, shortlist_cv_id).entries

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

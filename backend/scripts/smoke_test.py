# Manual tests to run to check and debug ingestion, indexing and retrieval behaviour
# Requires markdown files to be present in /documents and a valid OpenAI API key in .env

from app.config import Settings
from app.indexing import run_indexing
from app.vector_store import get_collection, make_openai_embed_fn, retrieve
from openai import OpenAI

settings = Settings()
client = OpenAI(api_key=settings.openai_api_key)
embed_fn = make_openai_embed_fn(client, settings.embedding_model)

print(run_indexing(settings, embed_fn))

embedding_calls = [0]

def counting_embed_fn(*args, **kwargs):
    embedding_calls[0] += 1
    return embed_fn(*args, **kwargs)

print("\nSecond indexing run:")
print(run_indexing(settings, counting_embed_fn))
print(f"Embedding function calls: {embedding_calls[0]}")

collection = get_collection(
    settings.chroma_path,
    settings.chroma_collection_name,
)

all_chunks = collection.get(
    include=["documents", "metadatas"],
)

for i, (chunk_id, document, metadata) in enumerate(
    zip(all_chunks["ids"], all_chunks["documents"], all_chunks["metadatas"])
):
    print(f"\n--- {chunk_id} | {metadata} ---")
    print(document)

print(f"Total chunks stored: {collection.count()}")

print("Chunks by source:")
for source in ["cv", "job_description"]:
    result = collection.get(
        where={"source": source},
        include=["metadatas"],
    )
    print(f"  {source}: {len(result['ids'])}")

queries = [
    "Has the candidate finished all of their exams?",
    "What qualifications and professional certifications does the candidate hold?",
    "What background does the candidate have?",
]

for query in queries:
    print(f"\nQUERY: {query}")
    results = retrieve(collection, query, embed_fn)

    for r in results:
        print(f"Distance: {r['distance']:.4f} | Source: {r['source']} | Section: {r['section']}")
        print(r["text"][:250])
        print()
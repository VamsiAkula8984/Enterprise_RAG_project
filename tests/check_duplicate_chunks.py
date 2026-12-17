from collections import defaultdict
from src.retrieval.basic_retriever import load_vector_store

vector_store = load_vector_store()

records = vector_store.get(
    include=["documents", "metadatas"]
)

chunks_by_page = defaultdict(list)
exact_duplicates = defaultdict(list)

for chunk_id, content, metadata in zip(
    records["ids"],
    records["documents"],
    records["metadatas"]
):
    source = metadata.get("source")
    page = metadata.get("page")

    chunks_by_page[(source, page)].append({
        "id": chunk_id,
        "content": content
    })

    exact_duplicates[(source, page, content)].append(chunk_id)

print("Total chunks in ChromaDB:", len(records["ids"]))

print("\nChunks per source and page:")

for (source, page), chunks in chunks_by_page.items():
    print(f"Page {page}: {len(chunks)} chunks")

print("\nExact duplicate chunks:")

duplicate_count = 0

for (source, page, content), ids in exact_duplicates.items():
    if len(ids) > 1:
        duplicate_count += 1
        print(f"\nSource: {source}")
        print(f"Page: {page}")
        print(f"Duplicate count: {len(ids)}")
        print(f"IDs: {ids}")

if duplicate_count == 0:
    print("No exact duplicate chunks found.")
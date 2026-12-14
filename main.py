from src.Ingestion import loaders, splitter, indexing



documents = loaders.load_documents("data/raw")

chunks = splitter.split_documents(documents)

vector_store = indexing.generate_embeddings(chunks)


query = "Explain lists in python."

results = vector_store.similarity_search(
    query=query,
    k=2
)

for i, doc in enumerate(results, start=1):

    print(f"\nResult {i}")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)

from src.retrieval.basic_retriever import get_retriever

retriever = get_retriever(
    metadata_filter={
        "topic": "python"
    }
)

#print(retriever)

results = retriever.invoke(
    "Explain lists"
)

for doc in results:
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)
    print("-" * 50)
import logging

from src.retrieval.multi_query_retriever import get_multi_query_retriever

# Enable logging to inspect generated queries
logging.basicConfig(level=logging.INFO)

logging.getLogger(
    "langchain_classic.retrievers.multi_query"
).setLevel(logging.INFO)


retriever = get_multi_query_retriever()

question = "Explain linear regression and tree based algorithms in Machine learning"

results = retriever.invoke(question)

print("\nNumber of unique documents:", len(results))

for i, doc in enumerate(results, start=1):

    print(f"\nDocument {i}")
    print("Content:", doc.page_content)
    print("Metadata:", doc.metadata)
    print("-" * 60)
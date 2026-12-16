
from src.retrieval.multi_query_retriever import get_multi_query_with_hybrid_retriever

retriever = get_multi_query_with_hybrid_retriever()

question = "What is gradient descent and its significance in linear regression?"

results = retriever.invoke(question)

print("Total unique documents:", len(results))

for i, doc in enumerate(results, start=1):

    print(f"\nDocument {i}")
    print("Content:", doc.page_content[:300])
    print("Metadata:", doc.metadata)
    print("-" * 60)

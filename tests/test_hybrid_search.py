from src.retrieval.basic_retriever import get_retriever
from src.retrieval.hybrid_search import get_hybrid_retriever

question = "Explain Contextual compression and how useful is it for RAG"

# Basic vector retrieval
vector_retriever = get_retriever()

vector_results = vector_retriever.invoke(question)

# Hybrid retrieval
hybrid_retriever = get_hybrid_retriever(candidate_k=10,weights=(0.5, 0.5))

hybrid_results = hybrid_retriever.invoke(question)

print("\nVECTOR SEARCH RESULTS")
for i, doc in enumerate(vector_results, 1):
    print(f"{i}. {doc.page_content[:150]}")

print("\nHYBRID SEARCH RESULTS")
for i, doc in enumerate(hybrid_results, 1):
    print(f"{i}. {doc.page_content[:150]}")
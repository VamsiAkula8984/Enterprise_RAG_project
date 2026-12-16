
from src.retrieval.multi_query_retriever import get_multi_query_with_hybrid_retriever
from src.retrieval.reranker import rerank_documents

question = "Name the advanced retrieval techniques we discussed"

retriever = get_multi_query_with_hybrid_retriever()

candidate_docs = retriever.invoke(question)

print("Candidate documents:", len(candidate_docs))


reranked_results = rerank_documents(
    query=question,
    documents=candidate_docs,
    top_n=5,
    return_scores=True
)

print("\nRERANKED DOCUMENTS")

for rank, (doc, score) in enumerate(
    reranked_results,
    start=1
):

    print(f"\nRank: {rank}")
    print(f"Relevance score: {score:.4f}")
    print("Content:", doc.page_content[:300])
    print("Metadata:", doc.metadata)
    print("-" * 60)

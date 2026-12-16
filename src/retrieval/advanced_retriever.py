
from src.retrieval.multi_query_retriever import get_multi_query_with_hybrid_retriever
from src.retrieval.reranker import rerank_documents


def get_advanced_retriever(candidate_k=10, final_k=5):

    # Initialize Multi-Query + Hybrid retrieval
    multi_query_hyb_retriever = get_multi_query_with_hybrid_retriever(k=candidate_k)

    def retrieve_and_rerank(question):

        # Stage 1: Retrieve candidate documents
        candidate_docs = multi_query_hyb_retriever.invoke(question)

        print(f"Retrieved {len(candidate_docs)} candidate documents.")

        # Stage 2: Cross-encoder reranking
        final_docs = rerank_documents(
            query=question,
            documents=candidate_docs,
            top_n=final_k
        )

        print(f"Selected {len(final_docs)} documents after reranking.")

        return final_docs

    return retrieve_and_rerank

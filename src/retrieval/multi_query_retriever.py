from langchain_classic.retrievers.multi_query import MultiQueryRetriever

from src.retrieval.basic_retriever import get_retriever
from src.models.chat_model import get_chat_model

from src.retrieval.hybrid_search import get_hybrid_retriever

def get_multi_query_retriever():

    # Existing ChromaDB retriever
    base_retriever = get_retriever()

    # Existing Gemini chat model
    llm = get_chat_model()

    # Multi-query retriever 
    # - fetches 4 alternative queries including original query.
    # returns union of relevant documents. Does not perform RRF.
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever, # to retrieve documents
        llm=llm, # to generate queries
        include_original=True # includes original user query and fetches results
    )

    return multi_query_retriever


def get_multi_query_with_hybrid_retriever(k = 6, rrf_wts = (0.5, 0.5)):

    # Hybrid retriever: BM25 + Vector + RRF
    hybrid_retriever = get_hybrid_retriever(
        candidate_k = k,
        weights = rrf_wts
    )

    llm = get_chat_model()

    multi_query_hyb_retriever = MultiQueryRetriever.from_llm(
        retriever=hybrid_retriever,
        llm=llm,
        include_original=True
    )

    return multi_query_hyb_retriever
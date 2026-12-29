from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers.ensemble import EnsembleRetriever
from langchain_core.documents import Document

#from src.retrieval.basic_retriever import get_vector_store
from src.ingestion.indexing import load_vector_store
from src.retrieval.basic_retriever import get_retriever

def get_indexed_documents(vector_store): #for BM25

    records = vector_store.get(include=["documents", "metadatas"])
    documents = []

    for content, metadata in zip(records["documents"], records["metadatas"]):
        if content is not None:
            documents.append(
                Document(
                    page_content=content,
                    metadata=metadata or {}
                )
            )

    if not documents:
        raise ValueError("No documents found in persisted directory.")

    return documents



def get_hybrid_retriever(candidate_k=6, weights=(0.5, 0.5)):

    # Get existing ChromaDB vector store
    vector_store = load_vector_store()

    # Vector search retrieval
    vector_retriever = get_retriever(k = candidate_k)

    # Load documents for BM25
    documents = get_indexed_documents(
        vector_store
    )

    # keyword based retrieval
    bm25_retriever = BM25Retriever.from_documents(
        documents,
        k=candidate_k
    )

    # Combine both retrievers using RRF
    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            bm25_retriever,
            vector_retriever
        ],
        weights=list(weights),
        c=60
    )

    return hybrid_retriever


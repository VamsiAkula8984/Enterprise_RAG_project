from langchain.tools import tool
from src.retrieval.basic_retriever import get_retriever

@tool
def multiply(a: int, b: int) -> int:
    """multiply two integers and return the result"""
    return a * b

@tool
def search_internal_documents(query: str) -> str:
    """
    Search the knowledge base for information
    about Python, Supervised Learning,Unsupervised Learning
    and Langchain.

    Use this tool when a question requires information from
    internal documents.
    """
    retriever = get_retriever()
    documents = retriever.invoke(query)

    if not documents:
        return "No relevant internal documents were found."

    results = []

    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")
        topic = doc.metadata.get("topic", "Unknown")

        result = (
            f"Document: {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Topic: {topic}\n"
            f"Content:\n{doc.page_content}"
        )

        results.append(result)

    return "\n\n".join(results)
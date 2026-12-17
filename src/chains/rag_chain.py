import os

from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.output_parsers import StrOutputParser

from src.retrieval.advanced_retriever import get_advanced_retriever

from src.retrieval.basic_retriever import get_retriever
from src.chains.prompts import rag_prompt
from src.models.chat_model import get_chat_model

from langchain_openrouter import ChatOpenRouter
from dotenv import load_dotenv


def format_docs(documents):

    formatted_docs = []

    for doc in documents:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        formatted_docs.append(
            f"""
            Source: {source}
            Page: {page}
            Content:
            {doc.page_content}
            """
        )

    return "\n\n".join(formatted_docs)


def build_rag_chain():

    llm = get_chat_model()
    #retriever = get_retriever()
    retrieve_and_rerank = get_advanced_retriever(
        candidate_k=10,
        final_k=5
    )

    answer_chain = (
        rag_prompt
        | llm
        | StrOutputParser()
    )

    rag_chain = (
        {
            "question": RunnablePassthrough(),
            "documents": retrieve_and_rerank
        }
        | RunnablePassthrough.assign(
            context=lambda x: format_docs(x["documents"])
        )
        | {
            "answer": answer_chain,
            "sources": RunnableLambda(
                lambda x: x["documents"]
            )
        }
    )

    return rag_chain



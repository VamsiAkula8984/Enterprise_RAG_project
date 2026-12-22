from typing import TypedDict
from langchain_core.documents import Document

from src.retrieval.advanced_retriever import get_advanced_retriever

from langchain_core.output_parsers import StrOutputParser
from src.chains.prompts import rag_prompt
from src.models.chat_model import get_chat_model

from langgraph.graph import StateGraph, START, END


class RAGState(TypedDict, total=False):
    question: str
    documents: list[Document]
    answer: str

# -------------------------  Retrieval node --------------------------------
# Calls existing advanced retriever and stores documents in state.
retrieve_and_rerank = get_advanced_retriever(
    candidate_k=10,
    final_k=5
)

def retrieval_node(state: RAGState):
    question = state["question"]

    documents = retrieve_and_rerank(question)

    return {
        "documents": documents
    }


# -------------------------  Generation node --------------------------------
# provides LLM with question and context and calls it to generate response.

llm = get_chat_model()

answer_chain = rag_prompt | llm | StrOutputParser()

def format_docs(documents):
    return "\n\n".join(
        doc.page_content for doc in documents
    )

def generation_node(state: RAGState):
    context = format_docs(state["documents"])

    answer = answer_chain.invoke({
        "question": state["question"],
        "context": context
    })

    return {"answer": answer}


# ---------------Register and connecting nodes-----------------
def build_rag_graph():

    builder = StateGraph(RAGState)

    builder.add_node("retrieve", retrieval_node)
    builder.add_node("generate", generation_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile()
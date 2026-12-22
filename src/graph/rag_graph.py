from typing import TypedDict
from langchain_core.documents import Document

from src.retrieval.advanced_retriever import get_advanced_retriever

from langchain_core.output_parsers import StrOutputParser
from src.chains.prompts import rag_prompt
from src.models.chat_model import get_chat_model

from langgraph.graph import StateGraph, START, END

from src.graph.graders import grading_chain, parser


class RAGState(TypedDict, total=False):
    question: str
    documents: list[Document]
    answer: str

    # for document grading
    relevant_documents: list[Document]
    retry_count: int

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

# ------------------------- document grading node --------------------------
def grade_documents_node(state: RAGState):

    question = state["question"]
    documents = state["documents"]

    relevant_documents = []

    for doc in documents:

        result = grading_chain.invoke({
            "question": question,
            "document": doc.page_content,
            "format_instructions": parser.get_format_instructions()
        })

        if result.binary_score == "yes":
            relevant_documents.append(doc)

    return {
        "relevant_documents": relevant_documents
    }

# routing function
def route_after_grading(state: RAGState):

    if state["relevant_documents"]:
        return "generate"

    return "no_relevant_documents"

def no_relevant_documents_node(state: RAGState):
    return {
        "answer": "I couldn't find sufficiently relevant information in the available knowledge base to answer your question."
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
    #context = format_docs(state["relevant_documents"])

    answer = answer_chain.invoke({
        "question": state["question"],
        "context": context
    })

    return {"answer": answer}


# ---------------Register and connecting nodes-----------------
def build_rag_graph():

    builder = StateGraph(RAGState)

    builder.add_node("retrieve", retrieval_node)
    #builder.add_node("grade_documents", grade_documents_node)
    builder.add_node("generate", generation_node)
    #builder.add_node("no_relevant_documents", no_relevant_documents_node)

    builder.add_edge(START, "retrieve")
    # builder.add_edge("retrieve", "grade_documents")
    # builder.add_conditional_edges(
    #     "grade_documents",
    #     route_after_grading,
    #     {
    #         "generate": "generate",
    #         "no_relevant_documents": "no_relevant_documents"
    #     }
    # )
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)
    #builder.add_edge("no_relevant_documents", END)

    return builder.compile()
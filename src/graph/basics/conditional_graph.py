from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class GraphState(TypedDict):
    question: str
    question_type: str
    response: str

def classify_question(state: GraphState):
    question = state["question"].lower()

    if "company policy" in question or "employee leave" in question:
        return {"question_type": "knowledge"}

    return {"question_type": "general"}

def general_node(state: GraphState):
    return {
        "response": "This is a general question. Answer directly."
    }

def retrieval_node(state: GraphState):
    return {
        "response": "This is a knowledge question. Retrieve relevant documents."
    }

def route_question(state: GraphState):
    if state["question_type"] == "knowledge":
        #return "retrieval_path"
        return "retrieval"

    #return "general_path"
    return "general"



builder = StateGraph(GraphState)

builder.add_node("classify", classify_question)
builder.add_node("general", general_node)
builder.add_node("retrieval", retrieval_node)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route_question
    # {
    #     "general_path": "general",
    #     "retrieval_path": "retrieval"
    # }
)   

builder.add_edge("general", END)
builder.add_edge("retrieval", END)

graph = builder.compile()


result = graph.invoke({
    #"question": "What is artificial intelligence?",
    "question": "What is the company policy for employee leave?",
    "question_type": "",
    "response": ""
})

print(result)
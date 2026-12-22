from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# ----------------  Creating state  -------------------------

class GraphState(TypedDict):
    name: str
    greeting: str
    response: str


# ------------------ creating nodes ------------------------

def greeting_node(state: GraphState):
    return {
        "greeting": f"Hello, {state['name']}!"
    }


def response_node(state: GraphState):
    return {
        "response": f"{state['greeting']} Welcome to LangGraph!"
    }

# ------------------ Creating Graph ----------------------------

# step1: Crate the builder
builder = StateGraph(GraphState)

# step2: Register nodes
builder.add_node("greeting", greeting_node)
builder.add_node("response", response_node)

# step3: Connect nodes using edges
builder.add_edge(START, "greeting")
builder.add_edge("greeting", "response")
builder.add_edge("response", END)

# step4: Complile the graph
graph = builder.compile()

#------------------------ Running the graph  ----------------------

result = graph.invoke({
    "name": "Vamsi"
})

print(result)






from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from src.models.chat_model import get_chat_model
from src.agents.tools import multiply

# Initialize model
llm = get_chat_model()

# Bind tools
tools = [multiply]
llm_with_tools = llm.bind_tools(tools)

# MessagesState is a prebuilt state schema that maintains a conversation's messages.
# It uses a message reducer, so new messages are appended rather than replacing the existing conversation history.

# Agent node
def agent_node(state: MessagesState):

    response = llm_with_tools.invoke(
        state["messages"]
    )

    return {
        "messages": [response]
    }


# Create graph

# ToolNode
# -------------------------------------
# We register our available tools with ToolNode.

# When the graph reaches this node, it:
# 1. Reads the most recent AIMessage.
# 2. Identifies its tool-call requests.
# 3. Executes the corresponding Python functions.
# 4. Creates ToolMessages containing the results.

builder = StateGraph(MessagesState)

builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")

# tools_condition: Predefined routing function
# - If the AIMessage contains tool calls, it routes to the tools node.
# - If there are no tool calls, it routes to END.

builder.add_conditional_edges("agent",tools_condition)

builder.add_edge("tools", "agent")

graph = builder.compile()
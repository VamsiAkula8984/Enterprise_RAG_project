from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import SystemMessage

from src.models.chat_model import get_chat_model
from src.agents.tools import search_internal_documents, calculate, get_current_date


# 1. Register tools
tools = [search_internal_documents, calculate, get_current_date]


# 2. Initialize the LLM and bind tools
llm = get_chat_model()
llm_with_tools = llm.bind_tools(tools)


# 3. Define system instructions
SYSTEM_PROMPT = """
You are an Expert in Python, Machine Learning, Generative AI and Langchain.

You have access to the following tools:

1. search_internal_documents:
   Search the company's internal knowledge base for Python, Machine Learning, Generative AI and Langchain information.

2. calculate:
   Perform arithmetic calculations.

3. get_current_date:
   Retrieve the current system date.

Answer the user's question using only the information provided in the retrieved context.

Follow these rules:

- Use search_internal_documents for questions requiring
  Python, Machine Learning, Generative AI and Langchain.
- Use calculate for arithmetic operations.
- Use get_current_date when the user asks for the current date.
- You can use multiple tools if a question requires them.
- Never invent internal information.
- Base internal answers on retrieved documents.
- If retrieved documents don't contain sufficient information,
  communicate that clearly.
- Provide clear and concise answers.

"""

# This is what MessagesState class looks like:
# class MessagesState(
#     *,
#     messages: list[AnyMessage]
# ): ...

# 4. Agent node
def agent_node(state: MessagesState):

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"] # unpacks state["messages"] list and inserts one afetr other.
    ]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }

def handle_tool_error(error: Exception) -> str:
    """Convert tool execution errors into readable messages."""

    return (
        "A tool execution error occurred. "
        f"Error details: {str(error)}. "
        "Please try another approach or inform the user."
    )


# 5. Build LangGraph
builder = StateGraph(MessagesState)

builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(tools, handle_tool_errors=handle_tool_error))

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")

graph = builder.compile()
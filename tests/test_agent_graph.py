from langchain_core.messages import HumanMessage

from src.agents.agent_graph import graph


question = "What are lists in python"

result = graph.invoke(
    {
        "messages": [
            HumanMessage(content=question)
        ]
    },
    config={"recursion_limit": 10}
)


print("\nFINAL CONVERSATION")

for message in result["messages"]:

    print("\nMessage type:", type(message).__name__)

    if message.content:
        print("Content:", message.content)

    if getattr(message, "tool_calls", None):
        print("Tool calls:", message.tool_calls)
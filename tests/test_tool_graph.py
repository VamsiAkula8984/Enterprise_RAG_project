from langchain_core.messages import HumanMessage
from src.agents.tool_graph import graph

result = graph.invoke({
    "messages": [
        HumanMessage(
            content="What is 25 multiplied by 4?"
        )
    ]
})

for message in result["messages"]:
    print(type(message).__name__)
    print(message.content)
    print("-" * 50)
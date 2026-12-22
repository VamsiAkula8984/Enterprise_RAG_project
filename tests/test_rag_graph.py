from src.graph.rag_graph import build_rag_graph

graph = build_rag_graph()

result = graph.invoke({
    "question": "What are python lists"
})

print("\nANSWER:")
print(result["answer"])

print("\nSOURCES:")
for doc in result["documents"]:
    print(doc.metadata)
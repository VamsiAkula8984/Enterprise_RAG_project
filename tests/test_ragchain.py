from src.chains.rag_chain import build_rag_chain

rag_chain = build_rag_chain()

response = rag_chain.invoke(
    "What is Python, and which programming-language styles does it support?"
)

print("\nANSWER:")
print(response["answer"])

print("\nSOURCES:")
for source in response["sources"]:
    print(source.metadata)
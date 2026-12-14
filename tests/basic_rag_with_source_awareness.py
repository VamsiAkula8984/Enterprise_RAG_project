# We want our output to be of this format. 
# {
#     "question": "How many annual leave days are available?",
#     "answer": "Employees are entitled to 20 days...",
#     "sources": [
#         {
#             "source": "leave_policy.txt",
#             "department": "HR",
#             "document_type": "Leave Policy"
#         }
#     ]
# }

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

import os

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

# 1. Initialize embeddings
embeddings = OpenAIEmbeddings(
    model="google/gemini-embedding-001",
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
    check_embedding_ctx_length=False
)

# 2. Load existing Chroma database
vector_store = Chroma(
    collection_name="enterprise_knowledge",
    embedding_function=embeddings,
    persist_directory="./vector_db"
)

# 3. Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# 4. Initialize chat model
llm = ChatOpenRouter(
    model="google/gemini-3.1-pro-preview",
    temperature=0,
    max_tokens=512,
    api_key=api_key
)

prompt = ChatPromptTemplate.from_template("""
You are an Enterprise Knowledge Assistant.

Answer the user's question using ONLY the provided context.

If the answer is not available in the context,
say that you do not have enough information.

Context:
{context}

Question:
{question}

Answer:
""")

# Approach1: Calls retriver twice.
# 1. for model.
# 2. for storing metadata.

# def format_docs(docs):
#     return "\n\n".join(
#         doc.page_content for doc in docs
#     )

# # Build a chain that preserves retrieved documents
# rag_chain = (
#     {
#         "context": retriever | format_docs,
#         "question": RunnablePassthrough()
#     }
#     | prompt
#     | llm
#     | StrOutputParser()
# )

# # Retrieve documents separately
# question = "How many annual leave days can employees take?"

# retrieved_docs = retriever.invoke(question)

# # Generate answer
# answer = rag_chain.invoke(question)

# # Extract source metadata
# sources = [
#     {
#         "source": doc.metadata.get("source"),
#         "department": doc.metadata.get("department"),
#         "document_type": doc.metadata.get("document_type")
#     }
#     for doc in retrieved_docs
# ]

# result = {
#     "question": question,
#     "answer": answer,
#     "sources": sources
# }

# print(result)

#-----------------------------------------------------------------------------------------------------------

# Single call - More efficient.

from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# Format documents for the LLM
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

# Extract source metadata
def extract_sources(docs):
    return [
        {
            "source": doc.metadata.get("source"),
            "department": doc.metadata.get("department"),
            "document_type": doc.metadata.get("document_type")
        }
        for doc in docs
    ]

# Create the answer generation chain
answer_chain = (
    prompt
    | llm
    | StrOutputParser()
)

# Retrieve documents exactly once
rag_chain = (
    {
        "question": RunnablePassthrough(),
        "documents": retriever
    }
    |
    RunnablePassthrough.assign(
        context=lambda x: format_docs(x["documents"])
    )
    |
    {
        "answer": answer_chain,
        "sources": RunnableLambda(
            lambda x: extract_sources(x["documents"])
        )
    }
)

# Execute
question = "How many annual leave days can employees take?"

result = rag_chain.invoke(question)

print("\nQuestion:")
print(question)

print("\nAnswer:")
print(result["answer"])

print("\nSources:")
for source in result["sources"]:
    print(source)

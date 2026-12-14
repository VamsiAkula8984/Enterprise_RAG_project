
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

embeddings = OpenAIEmbeddings(
    model="google/gemini-embedding-001",
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
    check_embedding_ctx_length=False
)

# Load existing persistent vector store
vector_store = Chroma(
    collection_name="enterprise_knowledge",
    embedding_function=embeddings,
    persist_directory="./vector_db"
)

# Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 2}
)

# Retrieve relevant documents
query = "How many annual leave days can employees take?"

results = retriever.invoke(query)

for i, doc in enumerate(results, start=1):
    print(f"\nDocument {i}")
    print("Content:", doc.page_content.strip())
    print("Metadata:", doc.metadata)

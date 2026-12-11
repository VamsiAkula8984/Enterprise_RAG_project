
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

# Initialize embedding model
embeddings = OpenAIEmbeddings(
    model="google/gemini-embedding-001",
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
    check_embedding_ctx_length=False
)

# Sample enterprise documents
documents = [
    Document(
        page_content="""
        Employees are entitled to 20 days of paid annual leave
        every calendar year. Leave requests must be submitted
        through the HR portal and approved by the reporting manager.
        """,
        metadata={
            "department": "HR",
            "document_type": "Leave Policy",
            "source": "leave_policy.txt"
        }
    ),

    Document(
        page_content="""
        Employees must use multi-factor authentication when
        accessing company applications remotely. Passwords must
        be changed according to the company's security policy.
        """,
        metadata={
            "department": "IT",
            "document_type": "Security Policy",
            "source": "security_policy.txt"
        }
    ),

    Document(
        page_content="""
        All production data pipelines must include logging,
        error handling, data validation and retry mechanisms.
        Pipeline failures must trigger an alert to the
        responsible engineering team.
        """,
        metadata={
            "department": "Engineering",
            "document_type": "Engineering Guidelines",
            "source": "engineering_guidelines.txt"
        }
    ),

    Document(
        page_content="""
        Employees working remotely must connect to company
        resources using the approved VPN. Public Wi-Fi should
        not be used to access sensitive company information
        without the required security protections.
        """,
        metadata={
            "department": "IT",
            "document_type": "Remote Work Security",
            "source": "remote_security.txt"
        }
    )
]


# Create a persistent Chroma vector store
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="enterprise_knowledge",
    persist_directory="./vector_db"
)

print("Documents successfully indexed!")
print("Number of documents:", vector_store._collection.count())


query = "How many annual leave days can employees take?"

results = vector_store.similarity_search(
    query=query,
    k=2
)

print("\nRetrieved Documents:\n")

for i, doc in enumerate(results, start=1):
    print(f"Result {i}")
    print("Content:", doc.page_content.strip())
    print("Metadata:", doc.metadata)
    print("-" * 50)


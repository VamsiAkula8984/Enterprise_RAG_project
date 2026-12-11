
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
#from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY not found")

embeddings = OpenAIEmbeddings(
    model="google/gemini-embedding-001",
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
    check_embedding_ctx_length=False
)

# Generate an embedding for a sample sentence
text = 'Retrieval-Augmented Generation'

vector = embeddings.embed_query(text)

print(len(vector))
print(vector[:10])

import os
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

# Load environment variables from .env
load_dotenv()

# Retrieve API key
api_key = os.getenv("OPENROUTER_API_KEY")

# Initialize Gemini through OpenRouter
llm = ChatOpenRouter(
    model="google/gemini-3.1-pro-preview",
    temperature=0.3,
    max_tokens = 512,
    api_key=api_key
)

# Send a test prompt
response = llm.invoke(
    "Explain Retrieval-Augmented Generation (RAG) in three simple sentences."
)

print("Response:\n")
print(response.content)
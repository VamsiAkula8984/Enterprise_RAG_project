import os
from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env
load_dotenv()

# Retrieve API key
# api_key = os.getenv("OPENROUTER_API_KEY")

api_key = os.getenv("GOOGLE_API_KEY")
print(api_key)


# Initialize Gemini through OpenRouter
# llm = ChatOpenRouter(
#     model="google/gemini-3.1-pro-preview",
#     temperature=0.3,
#     max_tokens = 512,
#     api_key=api_key
# )

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    max_tokens=2048,
    api_key = api_key
)

# Send a test prompt
response = llm.invoke(
    "Explain RAG"
)

print("Response:\n")
print(response.content)
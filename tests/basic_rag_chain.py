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

# 5. Create prompt template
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

# 6. Convert retrieved documents into text
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

# 7. Build the RAG chain
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 8. Ask a question
#question = "How many annual leave days can employees take?"
question = "What is the company's maternity leave policy?"


answer = rag_chain.invoke(question)

print("\nAnswer:")
print(answer)

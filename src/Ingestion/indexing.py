
import os
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from src.ingestion.ids import generate_chunk_id

load_dotenv()

#################################################################
################# Indexing the documents ########################
#################################################################
def init_embed_model():

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found")

    return OpenAIEmbeddings(
        model = "google/gemini-embedding-001",
        base_url = "https://openrouter.ai/api/v1",
        api_key = api_key,
        check_embedding_ctx_length = False,
        chunk_size = 50,
        max_retries = 2
    )


def generate_embeddings(chunks):

    embeddings = init_embed_model()

    vector_store = Chroma(
        collection_name="AI_Concepts",
        embedding_function=embeddings,
        persist_directory="./AI_concepts"
    )

    chunk_ids = [
        generate_chunk_id(chunk)
        for chunk in chunks
    ]

    vector_store.add_documents(documents = chunks, ids = chunk_ids)

    return vector_store

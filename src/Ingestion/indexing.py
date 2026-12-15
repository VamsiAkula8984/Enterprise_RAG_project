
import os
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from src.ingestion.ids import generate_chunk_id
from src.models.embedding_model import get_embedding_model

load_dotenv()

#################################################################
################# Indexing the documents ########################
#################################################################
def generate_embeddings(chunks):

    embeddings = get_embedding_model()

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

# to re-use existing vector store.
def load_vector_store():

    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name="AI_Concepts",
        embedding_function=embeddings,
        persist_directory="./AI_concepts"
    )

    return vector_store

from langchain_chroma import Chroma
from src.ingestion.indexing import load_vector_store

def get_retriever(metadata_filter=None):

    vector_store = load_vector_store()
    # print(vector_store._collection.count())

    if not vector_store:
        raise ValueError("Existing Vector Store fetch Unsuccessful!!!")

    search_config = {
        "k": 3
    }

    if metadata_filter:
        search_config["filter"] = metadata_filter

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs = search_config
    )

    return retriever
from langchain_chroma import Chroma
from src.ingestion.indexing import load_vector_store

def get_retriever():

    vector_store = load_vector_store()
    # print(vector_store._collection.count())

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    return retriever

# results = retriever.invoke(
#     "What is supervised learning?"
# )

# print(results)

# for doc in results:
#     print(doc.page_content)
#     print(doc.metadata)
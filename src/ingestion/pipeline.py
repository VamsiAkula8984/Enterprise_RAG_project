
from src.ingestion.loaders import load_documents
from src.ingestion.splitter import split_documents
from src.ingestion.indexing import generate_embeddings


def ingest_documents():

    print("Starting document ingestion...")

    docs = load_documents("data/raw")
    print(f"Documents loaded: {len(docs)}")

    if not docs:
        print("No documents found.")
        return None

    chunks = split_documents(docs)
    print(f"Chunks generated: {len(chunks)}")

    vector_store = generate_embeddings(chunks)

    collection_count = vector_store._collection.count()

    print("Ingestion completed!")
    print(f"Documents processed: {len(docs)}")
    print(f"Chunks processed: {len(chunks)}")
    print(f"Total chunks in ChromaDB: {collection_count}")

    return vector_store

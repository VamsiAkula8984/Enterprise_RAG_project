
from src.ingestion.loaders import load_documents
from src.ingestion.splitter import split_documents
from src.ingestion.indexing import generate_embeddings


def ingest_documents():

    print("Starting document ingestion...")

    # Step 1: Load documents
    docs = load_documents("data/raw")
    print(f"Documents loaded: {len(docs)}")

    if not docs:
        print("No documents found.")
        return None

    # Step 3: Split documents
    chunks = split_documents(docs)
    print(f"Chunks generated: {len(chunks)}")

    # Step 4: Index chunks
    vector_store = generate_embeddings(chunks)

    # Step 5: Collection statistics
    collection_count = vector_store._collection.count()

    print("Ingestion completed!")
    print(f"Documents processed: {len(docs)}")
    print(f"Chunks processed: {len(chunks)}")
    print(f"Total chunks in ChromaDB: {collection_count}")

    return vector_store

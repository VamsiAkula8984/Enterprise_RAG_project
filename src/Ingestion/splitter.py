#################################################################
################# Splitting the documents  ######################
#################################################################

from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(docs):
    # Initialize the text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )

    # Split the loaded documents
    chunks = text_splitter.split_documents(docs)

    print("Original documents:", len(docs))
    print("Generated chunks:", len(chunks))
    print("Chunking successful!!!!")
    print("\n")

    return chunks

    # Inspect the first few chunks
    # for i, chunk in enumerate(chunks[:5], start=1):
    #     print(f"\n--- Chunk {i} ---")
    #     print("Content:", chunk.page_content)
    #     print("Metadata:", chunk.metadata)
    #     print("Characters:", len(chunk.page_content))
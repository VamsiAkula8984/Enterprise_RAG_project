from langchain_community.document_loaders import (
    DirectoryLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

from langchain_community.document_loaders.merge import MergedDataLoader

#################################################################
################# Loading the documents  ######################
#################################################################

def load_documents(path):
    #  Define a dictionary mapping glob patterns to their specific loader classes
    loaders_map = {
        "**/*.pdf": {
            "loader_cls": PyPDFLoader,
            "loader_kwargs": {}
        },
        "**/*.txt": {
            "loader_cls": TextLoader,
            "loader_kwargs": {
                "encoding": "utf-8"
            }
        },
        "**/*.docx": {
            "loader_cls": Docx2txtLoader,
            "loader_kwargs": {}
        }
    }

    # 2. Create a DirectoryLoader for each file type
    loaders = [
        DirectoryLoader(path, glob=pattern, loader_cls=loader_config["loader_cls"], loader_kwargs=loader_config["loader_kwargs"])
        for pattern, loader_config in loaders_map.items()
    ]

    # 3. Merge all loaders into one and load
    merged_loader = MergedDataLoader(loaders=loaders)
    docs = merged_loader.load()

    # 4. Revamping metadata
    for doc in docs:
        doc.metadata.pop("producer", None)
        doc.metadata.pop("creator", None)
        doc.metadata.pop("creationdate", None)
        doc.metadata.pop("page_label", None)
        doc.metadata.update({
                "topic": doc.metadata['source'].split("\\")[3],
                "file_type": doc.metadata['source'].split(".")[-1]
            })

    print("Documents loaded successfully!!!!")
    print("Total documents created: ", len(docs))
    print("\n")

    return docs


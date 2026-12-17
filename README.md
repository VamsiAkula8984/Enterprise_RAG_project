# Enterprise_knowledge_assistant_RAG_project

## Initial setup
### Creating virtual environment

Make sure to use Python 3.12 Interpreter as LangChain has a problem when you work with Python 3.15 
```console
py -3.12 -m venv .venv
```

Then activate your virtual env.
```console
.venv\Scripts\Activate 
```

### Create requirements.txt
Store all the libraries/packages you want to import in the project.
```console
pip install -r requirements.txt 
```

### Create .env
Store your API keys here.

### Additional packages installed using PIP
```console
pip install -U langchain-text-splitters
pip install -U langchain-community pypdf docx2txt 
pip install -U langchain-community rank_bm25 langchain-classic
pip install -U sentence-transformers
pip install ragas
```

## How to run the project
### Running basic RAG
- First create vector store.
    ```console
    python -m tests.test_document_ingestion_pipeline
    ```
- Then run RAG
    ```console
    python -m tests.ragchain
    ```
You only need to run **create vector store** command once. Once executed, we can reuse the vector store and run RAG chain directly.

Make sure to re-index your vector store if there are any changes in knowledge base.

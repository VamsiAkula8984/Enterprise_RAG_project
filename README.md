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

```

### Additional notes
- Run your test_pipeline.py as module.
```console
python -m tests.test_pipeline
```

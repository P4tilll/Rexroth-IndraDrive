# Bosch Rexroth Troubleshooting Assistant

This is a Streamlit RAG application for answering questions from the supplied Bosch Rexroth troubleshooting guide.

## Setup

Requires Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

The existing `.env` file is used and must contain `GROQ_API_KEY`. Do not commit or share it.

## Run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The PDF is indexed on first launch and the FAISS index is stored in `vector_store/faiss_index`. The semantic cache is stored in `cache/semantic_cache.db`.

To rebuild the index, delete `vector_store/faiss_index/index.faiss` and restart the application.

import hashlib
from pathlib import Path

from langchain_community.vectorstores import FAISS

from src.config import PDF_PATH, VECTOR_STORE_DIR
from src.document_loader import load_pdf
from src.document_chunker import split_documents


def rebuild_index(embeddings):
    documents = split_documents(load_pdf(PDF_PATH))
    index = FAISS.from_documents(documents, embeddings)
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    index.save_local(str(VECTOR_STORE_DIR))
    return index


def needs_rebuild():
    if not (VECTOR_STORE_DIR / "index.faiss").exists():
        return True
    return False


def get_vector_store(embeddings):
    if needs_rebuild():
        return rebuild_index(embeddings)
    try:
        return FAISS.load_local(
            str(VECTOR_STORE_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception:
        return rebuild_index(embeddings)

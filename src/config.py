import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1024"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))
FACTUAL_TOP_K = int(os.getenv("FACTUAL_TOP_K", "2"))
BROAD_TOP_K = int(os.getenv("BROAD_TOP_K", "20"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))
QUERY_EXPANSION_COUNT = 3
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.90"))

PDF_PATH = ROOT / "data" / "troubleshooting_guide.pdf"
if not PDF_PATH.exists():
    fallback = ROOT / "Rexroth IndraDrive.pdf"
    if fallback.exists():
        PDF_PATH = fallback
VECTOR_STORE_DIR = ROOT / "vector_store" / "faiss_index"
CACHE_DB = ROOT / "cache" / "semantic_cache.db"

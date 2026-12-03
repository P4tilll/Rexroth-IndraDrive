import time

from src.config import BROAD_TOP_K, FACTUAL_TOP_K


def chunk_key(chunk):
    metadata = chunk.metadata
    return (metadata.get("source"), metadata.get("page"), chunk.page_content)


def retrieve(vector_store, original_query, expansions, category):
    started = time.perf_counter()
    k = FACTUAL_TOP_K if category == "FACTUAL" else BROAD_TOP_K
    unique = {}
    for query in [original_query, *expansions]:
        docs = vector_store.similarity_search_with_score(query, k=k)
        for doc, score in docs:
            key = chunk_key(doc)
            if key not in unique:
                unique[key] = {
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "troubleshooting_guide.pdf"),
                    "page": doc.metadata.get("page"),
                    "score": float(score),
                }
    results = list(unique.values())
    if category == "FACTUAL":
        results = sorted(results, key=lambda item: item["score"])[:FACTUAL_TOP_K]
    return results, time.perf_counter() - started

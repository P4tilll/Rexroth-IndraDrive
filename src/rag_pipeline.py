import time

from src.config import RERANK_TOP_K
from src.query_classifier import classify_query
from src.query_expansion import expand_query
from src.response_generator import generate_response
from src.retriever import retrieve


IRRELEVANT_MESSAGE = (
    "Sorry, this question appears to be outside the scope of the Bosch Rexroth "
    "troubleshooting guide. Please ask a question related to the document."
)


def run_pipeline(query, vector_store, cache, reranker=None):
    start = time.perf_counter()
    diagnostics = {
        "original_query": query,
        "classification": None,
        "expansions": [],
        "retrieved_chunks": [],
        "reranked_chunks": [],
        "final_chunks": [],
        "latencies": {},
        "cache": {},
        "route": "",
        "answer": "",
    }

    t0 = time.perf_counter()
    diagnostics["classification"] = classify_query(query)
    diagnostics["latencies"]["classification"] = time.perf_counter() - t0
    category = diagnostics["classification"]["category"]
    diagnostics["route"] = category
    if category == "IRRELEVANT":
        diagnostics["answer"] = IRRELEVANT_MESSAGE
        diagnostics["latencies"]["total"] = time.perf_counter() - start
        return diagnostics

    cache_result = cache.lookup(query)
    diagnostics["cache"] = cache_result
    if cache_result["hit"]:
        diagnostics["answer"] = cache_result["response"]
        diagnostics["route"] = f"{category} / CACHE HIT"
        diagnostics["latencies"]["cache_lookup"] = cache_result["latency"]
        diagnostics["latencies"]["total"] = time.perf_counter() - start
        return diagnostics

    diagnostics["latencies"]["cache_lookup"] = cache_result["latency"]

    t0 = time.perf_counter()
    diagnostics["expansions"] = expand_query(query)
    diagnostics["latencies"]["query_expansion"] = time.perf_counter() - t0

    chunks, retrieval_latency = retrieve(vector_store, query, diagnostics["expansions"], category)
    diagnostics["latencies"]["retrieval"] = retrieval_latency

    if category == "BROAD" and reranker:
        t0 = time.perf_counter()
        diagnostics["reranked_chunks"] = reranker.rerank(query, chunks)
        diagnostics["latencies"]["reranking"] = time.perf_counter() - t0
        final_chunks = diagnostics["reranked_chunks"][:RERANK_TOP_K]
    else:
        final_chunks = chunks

    diagnostics["retrieved_chunks"] = chunks
    diagnostics["final_chunks"] = final_chunks

    t0 = time.perf_counter()
    diagnostics["answer"] = generate_response(query, final_chunks)
    diagnostics["latencies"]["generation"] = time.perf_counter() - t0

    entry_id = cache.add(
        query,
        diagnostics["answer"],
        category,
        {
            "sources": [
                {"source": item["source"], "page": item.get("page")}
                for item in final_chunks
            ]
        },
    )
    diagnostics["cache"]["new_entry_id"] = entry_id
    diagnostics["cache"]["new_entry_added"] = True
    diagnostics["latencies"]["total"] = time.perf_counter() - start
    return diagnostics

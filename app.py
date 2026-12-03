import time

import streamlit as st

from src.config import PDF_PATH, SEMANTIC_CACHE_THRESHOLD
from src.embeddings import get_embeddings
from src.rag_pipeline import run_pipeline
from src.reranker import Reranker
from src.semantic_cache import SemanticCache
from src.vector_store import get_vector_store


st.set_page_config(
    page_title="Bosch Rexroth Troubleshooting Assistant",
    layout="wide",
)


@st.cache_resource
def initialize():
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)
    cache = SemanticCache(embeddings, threshold=SEMANTIC_CACHE_THRESHOLD)
    try:
        reranker = Reranker()
    except Exception as exc:
        reranker = None
        st.session_state["reranker_error"] = str(exc)
    return vector_store, cache, reranker


if "conversation" not in st.session_state:
    st.session_state.conversation = []
if "latest" not in st.session_state:
    st.session_state.latest = None

try:
    vector_store, cache, reranker = initialize()
except Exception as exc:
    st.error("Application initialization failed. Please verify the PDF, models, dependencies, and Groq API key.")
    st.stop()

left, center, right = st.columns([1.15, 2.4, 1.15], gap="large")

with left:
    st.markdown("### Previous questions")
    if not st.session_state.conversation:
        st.caption("No questions asked in this session.")
    for index, item in enumerate(reversed(st.session_state.conversation)):
        with st.expander(item["query"], expanded=False):
            st.markdown("**Assistant**")
            st.write(item["answer"])

with center:
    st.title("Bosch Rexroth Troubleshooting Assistant")
    st.caption(f"Guide: {PDF_PATH.name}")

    query = st.chat_input("Ask a troubleshooting question")
    if query:
        with st.spinner("Processing the question..."):
            try:
                diagnostics = run_pipeline(query, vector_store, cache, reranker)
                st.session_state.latest = diagnostics
                st.session_state.conversation.append(
                    {"query": query, "answer": diagnostics["answer"]}
                )
            except Exception:
                st.error("The request could not be completed. Please check the API, internet connection, and model configuration.")

    if st.session_state.latest:
        diagnostics = st.session_state.latest
        st.markdown("#### Original Query")
        st.write(diagnostics["original_query"])

        classification = diagnostics["classification"]
        if classification:
            c1, c2 = st.columns(2)
            c1.metric("Classifier Prediction", classification["category"])
            c2.metric("Selected Route", diagnostics["route"])
            st.caption(classification["reason"])

        if diagnostics["expansions"]:
            st.markdown("#### Query Expansion")
            for number, expansion in enumerate(diagnostics["expansions"], 1):
                st.write(f"{number}. {expansion}")

        st.markdown("#### Retrieval Results")
        chunks = diagnostics["retrieved_chunks"]
        if chunks:
            for index, chunk in enumerate(chunks, 1):
                title = f"Chunk {index} | {chunk['source']} | Page {chunk.get('page', 'unknown')}"
                with st.expander(title):
                    st.write(chunk["content"])
                    score = chunk.get("rerank_score")
                    if score is not None:
                        st.caption(f"Cross-encoder score: {score:.4f}")
                    elif "score" in chunk:
                        st.caption(f"Similarity score: {chunk['score']:.4f}")
        else:
            st.caption("No document chunks retrieved.")

        if diagnostics["reranked_chunks"]:
            st.markdown("#### Cross-Encoder Reranking")
            for index, chunk in enumerate(diagnostics["reranked_chunks"], 1):
                selected = " (selected)" if chunk in diagnostics["final_chunks"] else ""
                st.write(
                    f"{index}. Page {chunk.get('page', 'unknown')} — "
                    f"{chunk['rerank_score']:.4f}{selected}"
                )

        st.markdown("#### Final Answer")
        st.success(diagnostics["answer"])

        st.markdown("#### Latency")
        metric_columns = st.columns(4)
        latencies = diagnostics["latencies"]
        labels = [
            ("classification", "Classification"),
            ("cache_lookup", "Cache"),
            ("query_expansion", "Expansion"),
            ("retrieval", "Retrieval"),
            ("reranking", "Reranking"),
            ("generation", "Generation"),
            ("total", "Total"),
        ]
        for column, (key, label) in zip(metric_columns * 2, labels):
            if key in latencies:
                column.metric(label, f"{latencies[key] * 1000:.0f} ms")

with right:
    st.markdown("### Semantic Cache")
    stats = cache.stats()
    r1, r2 = st.columns(2)
    r1.metric("Entries", stats["entries"])
    r2.metric("Hit ratio", f"{stats['hit_ratio']:.1%}")
    r1, r2 = st.columns(2)
    r1.metric("Hits", stats["hits"])
    r2.metric("Misses", stats["misses"])

    if st.button("Refresh cache"):
        stats = cache.stats()
        st.rerun()

    if st.session_state.latest:
        cache_activity = st.session_state.latest["cache"]
        if cache_activity:
            status = "HIT" if cache_activity.get("hit") else "MISS"
            st.info(f"Latest activity: {status}")
            st.caption(f"Closest similarity: {cache_activity.get('score', 0.0):.4f}")
            if cache_activity.get("new_entry_added"):
                st.caption(f"Added entry #{cache_activity['new_entry_id']}")

    st.markdown("#### Cache Entries")
    entries = cache.list_entries()
    if not entries:
        st.caption("No cached responses yet.")
    for entry in entries:
        with st.expander(entry["query"]):
            st.caption(f"{entry['category']} | #{entry['id']}")
            st.write(entry["response"])

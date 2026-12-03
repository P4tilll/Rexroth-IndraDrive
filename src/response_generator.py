from src.llm import get_llm


def generate_response(query, chunks):
    if not chunks:
        return "I could not find sufficient evidence in the troubleshooting guide to answer this question."
    context = "\n\n".join(
        f"[Source: {item['source']}, Page: {item.get('page', 'unknown')}]\n{item['content']}"
        for item in chunks
    )
    prompt = """Answer the user's question using only the retrieved Bosch Rexroth document context.
Provide a clear, actionable explanation. Preserve important technical terminology.
Include source page references wherever possible. Do not invent procedures, specifications, or error-code meanings.
If the context is insufficient, explicitly say so."""
    response = get_llm(temperature=0.2).invoke(
        [("system", prompt), ("human", f"Question: {query}\n\nDocument context:\n{context}")]
    )
    return str(response.content)

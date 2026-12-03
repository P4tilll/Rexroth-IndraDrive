import json
import re

from src.llm import get_llm


SYSTEM_PROMPT = """You classify questions for a Bosch Rexroth troubleshooting guide.
Return exactly one JSON object with keys category and reason.
FACTUAL: a direct question answerable with a small number of specific document facts.
BROAD: a diagnostic or troubleshooting question spanning multiple concepts or procedures.
IRRELEVANT: unrelated to Bosch Rexroth, this guide, or troubleshooting.
Never include markdown or text outside the JSON object."""


def classify_query(query: str):
    response = get_llm(temperature=0).invoke(
        [
            ("system", SYSTEM_PROMPT),
            ("human", f"Question: {query}\nClassify it."),
        ]
    )
    text = str(response.content)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("The classifier returned malformed output.")
    result = json.loads(match.group(0))
    category = str(result.get("category", "")).strip().upper()
    if category not in {"FACTUAL", "BROAD", "IRRELEVANT"}:
        raise ValueError("The classifier returned an unexpected category.")
    return {"category": category, "reason": str(result.get("reason", "No reason provided."))}

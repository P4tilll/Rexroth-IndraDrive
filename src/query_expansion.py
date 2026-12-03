import json
import re

from src.llm import get_llm


def expand_query(query: str):
    prompt = """Generate exactly three alternative phrasings of the user's question.
Preserve the same document-related intent. Use different terminology where appropriate.
Return only a JSON object in this shape: {"expansions":["...","...","..."]}"""
    response = get_llm(temperature=0.3).invoke([("system", prompt), ("human", query)])
    text = str(response.content)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("Query expansion returned malformed output.")
    expansions = json.loads(match.group(0)).get("expansions", [])
    expansions = [str(item).strip() for item in expansions if str(item).strip()]
    if len(expansions) != 3:
        raise ValueError("Query expansion did not return exactly three alternatives.")
    return expansions

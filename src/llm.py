from langchain_groq import ChatGroq

from src.config import LLM_MODEL


def get_llm(temperature=0.1):
    return ChatGroq(model=LLM_MODEL, temperature=temperature)

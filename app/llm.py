"""LLM через Groq API."""

from langchain_groq import ChatGroq
from app.config import settings


def get_llm():
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY не задан в .env — получите на https://console.groq.com")
    return ChatGroq(model=settings.llm_model, api_key=settings.groq_api_key, temperature=settings.llm_temperature)

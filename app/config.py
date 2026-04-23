"""Конфигурация из .env."""

import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env"))


class Settings:
    groq_api_key = os.getenv("GROQ_API_KEY", "")
    hf_api_token = os.getenv("HF_API_TOKEN", "")
    llm_model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    llm_temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    embedding_model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    chroma_dir = os.getenv("CHROMA_DIR", "./chroma_db")
    upload_dir = os.getenv("UPLOAD_DIR", "./uploads")
    chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
    retriever_k = int(os.getenv("RETRIEVER_K", "5"))


settings = Settings()

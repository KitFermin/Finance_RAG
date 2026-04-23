"""Эмбеддинги: локальная мультиязычная модель."""

import logging
from app.config import settings

logger = logging.getLogger(__name__)
_model = None


def get_embeddings():
    global _model
    if _model is not None:
        return _model

    from langchain_huggingface import HuggingFaceEmbeddings
    logger.info("Загрузка модели эмбеддингов...")
    _model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info("Модель загружена")
    return _model
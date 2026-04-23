"""Тесты RAG. Нужен загруженный документ + GROQ_API_KEY."""
import pytest
from app import store, rag

def _col():
    cols = store.list_collections()
    if not cols: pytest.skip("Загрузите PDF сначала")
    return cols[0]

class TestRAG:
    def test_answer(self):
        r = rag.ask("Какие основные результаты?", _col())
        assert len(r["answer"]) > 10
        assert len(r["sources"]) > 0

    def test_time(self):
        r = rag.ask("Выручка?", _col())
        assert r["time"] < 30

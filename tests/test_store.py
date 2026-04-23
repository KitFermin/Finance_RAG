"""Тесты ChromaDB."""
import pytest, shutil, os
from langchain_core.documents import Document
from app import store

@pytest.fixture(autouse=True)
def clean():
    d = "./test_chroma"
    orig = store.settings.chroma_dir
    store.settings.chroma_dir = d
    yield
    store.settings.chroma_dir = orig
    if os.path.exists(d): shutil.rmtree(d)

class TestStore:
    def test_index_and_search(self):
        docs = [
            Document(page_content="Выручка составила 5 млрд рублей", metadata={"source":"t","page":1,"chunk_id":0}),
            Document(page_content="Открыт новый офис в Москве", metadata={"source":"t","page":2,"chunk_id":1}),
        ]
        store.index_documents(docs, "test")
        results = store.search("выручка", "test", k=1)
        assert len(results) >= 1

    def test_sanitize(self):
        r = store._sanitize("Отчёт_2024.pdf")
        assert all(c.isascii() or c in "._-" for c in r)
        assert len(r) >= 3

"""Тесты загрузки PDF."""
import os, pytest
from app.pdf_loader import load_and_split_pdf, _clean

class TestClean:
    def test_spaces(self):
        assert _clean("слово    слово") == "слово слово"

    def test_hyphen(self):
        assert _clean("фи-\nнансовый") == "финансовый"

    def test_page_numbers(self):
        result = _clean("текст\n\n42\n\nпродолжение")
        assert "42" not in result

class TestLoadPdf:
    def test_load(self):
        pdfs = [f for f in os.listdir("uploads") if f.endswith(".pdf")]
        if not pdfs:
            pytest.skip("Нет PDF в uploads/")
        chunks = load_and_split_pdf(f"uploads/{pdfs[0]}")
        assert len(chunks) > 0
        assert all("source" in c.metadata for c in chunks)
        assert all("page" in c.metadata for c in chunks)

    def test_nonexistent(self):
        with pytest.raises(Exception):
            load_and_split_pdf("nonexistent.pdf")

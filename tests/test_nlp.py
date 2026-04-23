"""Тесты NLP."""
from app.nlp import extract_entities

TEXT = """
ПАО Сбербанк опубликовал отчёт за 2023 год.
Герман Греф отметил рост выручки.
Офисы в Москве. Прибыль 1 508 млрд руб.
"""

class TestNER:
    def test_orgs(self):
        e = extract_entities(TEXT)
        assert any("сбербанк" in o.lower() for o in e["organizations"])

    def test_persons(self):
        e = extract_entities(TEXT)
        assert any("греф" in p.lower() for p in e["persons"])

    def test_money(self):
        e = extract_entities(TEXT)
        assert len(e["money"]) > 0

    def test_dates(self):
        e = extract_entities(TEXT)
        assert any("2023" in d for d in e["dates"])

    def test_empty(self):
        e = extract_entities("")
        assert all(len(v) == 0 for v in e.values())

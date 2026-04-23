"""NLP: NER (Natasha), тональность (LLM), ключевые слова."""

import re
from collections import Counter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from app.llm import get_llm
from app import store


def extract_entities(text: str) -> dict:
    from natasha import Segmenter, MorphVocab, NewsEmbedding, NewsNERTagger, Doc
    seg, morph, emb = Segmenter(), MorphVocab(), NewsEmbedding()
    ner = NewsNERTagger(emb)
    doc = Doc(text)
    doc.segment(seg)
    doc.tag_ner(ner)
    for span in doc.spans:
        span.normalize(morph)

    ent = {"persons": [], "organizations": [], "locations": [], "dates": [], "money": []}
    for span in doc.spans:
        name = span.normal or span.text
        if span.type == "PER": ent["persons"].append(name)
        elif span.type == "ORG": ent["organizations"].append(name)
        elif span.type == "LOC": ent["locations"].append(name)

    for p in [r"\d{1,2}[./]\d{1,2}[./]\d{2,4}", r"\d{4}\s*г(?:од)?",
              r"(?:январ|феврал|март|апрел|ма[йя]|июн|июл|август|сентябр|октябр|ноябр|декабр)\w*\s+\d{4}"]:
        ent["dates"].extend(re.findall(p, text, re.IGNORECASE))
    for p in [r"\d[\d\s.,]*(?:млн|млрд|тыс|руб|долл|\$|€|₽|USD|RUB|EUR)"]:
        ent["money"].extend(re.findall(p, text, re.IGNORECASE))

    for key in ent:
        seen = set()
        ent[key] = [x.strip() for x in ent[key] if x.strip() and x.strip().lower() not in seen and not seen.add(x.strip().lower())]
    return ent


def extract_entities_from_collection(col: str) -> dict:
    docs = store.search("компания организация дата сумма", col, k=15)
    return extract_entities("\n".join(d.page_content for d in docs))


def analyze_sentiment(col: str) -> dict:
    docs = store.search("результаты прибыль убытки рост снижение риски", col, k=10)
    ctx = "\n\n".join(d.page_content for d in docs)
    raw = (ChatPromptTemplate.from_template(
        "Проанализируй тональность финансового документа.\n"
        "ТОНАЛЬНОСТЬ: [позитивная/негативная/нейтральная]\nОЦЕНКА: [-1.0 до 1.0]\nАНАЛИЗ: [3-5 предложений]\n\nКонтекст:\n{context}"
    ) | get_llm() | StrOutputParser()).invoke({"context": ctx})

    overall, score, details = "нейтральная", 0.0, raw
    for line in raw.split("\n"):
        lo = line.lower().strip()
        if "тональность:" in lo:
            overall = "позитивная" if "позитив" in lo else ("негативная" if "негатив" in lo else "нейтральная")
        elif "оценка:" in lo:
            nums = re.findall(r"-?[\d.]+", line)
            if nums:
                try: score = max(-1.0, min(1.0, float(nums[0])))
                except: pass
        elif "анализ:" in lo:
            details = line.split(":", 1)[1].strip() if ":" in line else line
    return {"overall": overall, "score": score, "details": details}


def analyze_chunk_sentiments(col: str) -> list[dict]:
    queries = ["прибыль выручка результаты", "риски убытки снижение", "рост достижения стратегия"]
    all_docs, seen = [], set()
    for q in queries:
        for d in store.search(q, col, k=5):
            cid = d.metadata.get("chunk_id")
            if cid not in seen:
                seen.add(cid)
                all_docs.append(d)
    if not all_docs: return []

    chunks_text = "".join(f"\n[{i+1}]: {d.page_content[:300]}\n" for i, d in enumerate(all_docs[:12]))
    raw = (ChatPromptTemplate.from_template(
        "Для каждого фрагмента определи тональность: позитивная, негативная, нейтральная.\nN: тональность\n\n{chunks}"
    ) | get_llm() | StrOutputParser()).invoke({"chunks": chunks_text})

    results = []
    for i, d in enumerate(all_docs[:12]):
        sent = "нейтральная"
        for line in raw.split("\n"):
            if line.strip().startswith(f"{i+1}:"):
                lo = line.lower()
                sent = "позитивная" if "позитив" in lo else ("негативная" if "негатив" in lo else "нейтральная")
                break
        results.append({"page": d.metadata.get("page", 0), "sentiment": sent, "preview": d.page_content[:100]})
    return results


def extract_keywords(col: str, top_n: int = 50) -> dict:
    docs = store.search("результаты деятельность показатели", col, k=20)
    text = " ".join(d.page_content for d in docs).lower()
    stop = {"и","в","на","с","по","за","от","из","к","о","об","до","не","но","а","что","как","это",
            "для","при","или","то","так","его","её","их","она","он","они","мы","вы","был","была",
            "было","были","быть","будет","также","более","может","которые","который","которая",
            "всего","этого","того","данных","данной","составил","составила","числе","общей","том",
            "млн","млрд","тыс","руб","год","года","году","лет","рублей","период","отчетный"}
    words = re.findall(r"[а-яёА-ЯЁ]{4,}", text)
    return dict(Counter(w for w in words if w not in stop).most_common(top_n))

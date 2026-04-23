"""Оценка качества: рейтинги + автооценка."""

import json, os, re, time
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from app.llm import get_llm

FEEDBACK_FILE = "./feedback.json"

def _load():
    if os.path.exists(FEEDBACK_FILE):
        with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def _save(data):
    with open(FEEDBACK_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def save_rating(question, answer, rating, collection):
    fb = _load()
    fb.append({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "collection": collection,
               "question": question, "answer": answer[:500], "rating": rating})
    _save(fb)

def auto_evaluate(question, answer, context):
    """Автооценка с улучшенным парсингом."""
    prompt = ChatPromptTemplate.from_template(
        "You are evaluating a RAG system answer.\n\n"
        "Question: {question}\n"
        "Answer: {answer}\n"
        "Context from documents: {context}\n\n"
        "Rate the answer on two metrics from 0.0 to 1.0:\n"
        "1. FAITHFULNESS - is the answer based on the context? (1.0 = fully based, 0.0 = made up)\n"
        "2. RELEVANCY - does the answer address the question? (1.0 = perfectly, 0.0 = not at all)\n\n"
        "Reply EXACTLY in this format, nothing else:\n"
        "FAITHFULNESS: <number>\n"
        "RELEVANCY: <number>"
    )
    try:
        raw = (prompt | get_llm() | StrOutputParser()).invoke({
            "question": question, "answer": answer, "context": context[:2000]
        })
    except Exception:
        return {"faithfulness": 0.5, "relevancy": 0.5, "comment": "evaluation error"}

    # Парсинг — ищем любые числа после ключевых слов
    faith, rel = 0.5, 0.5
    nums = re.findall(r'(\d+\.?\d*)', raw)

    # Попробуем найти по ключевым словам
    for line in raw.split("\n"):
        lo = line.lower().strip()
        line_nums = re.findall(r'(\d+\.?\d*)', line)
        if not line_nums:
            continue
        val = min(1.0, max(0.0, float(line_nums[0])))
        if "faith" in lo:
            faith = val
        elif "relevan" in lo:
            rel = val

    # Fallback: если не нашли по словам, берём первые два числа
    if faith == 0.5 and rel == 0.5 and len(nums) >= 2:
        faith = min(1.0, max(0.0, float(nums[0])))
        rel = min(1.0, max(0.0, float(nums[1])))

    return {"faithfulness": faith, "relevancy": rel, "comment": raw[:200]}

def get_stats():
    fb = _load()
    if not fb:
        return {"total": 0, "avg": 0, "ratings": [], "history": []}
    ratings = [f["rating"] for f in fb if "rating" in f]
    return {"total": len(fb), "avg": round(sum(ratings)/len(ratings), 2) if ratings else 0,
            "ratings": ratings, "history": fb[-10:]}
"""Автоанализ: резюме, KPI, риски, выводы."""

import json
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from app.llm import get_llm
from app import store


def _ask(tpl, ctx):
    return (ChatPromptTemplate.from_template(tpl) | get_llm() | StrOutputParser()).invoke({"context": ctx})

def _ctx(col, q, k=10):
    return "\n\n".join(f"[{d.metadata.get('source','?')}, стр. {d.metadata.get('page','?')}]\n{d.page_content}" for d in store.search(q, col, k=k))


def summary(col):
    return _ask("Составь краткое резюме (5-7 предложений). Тип документа, период, организация, результаты.\n\nКонтекст:\n{context}\n\nРезюме:",
                 _ctx(col, "основные результаты деятельности итоги"))

def extract_kpi(col):
    qs = ["выручка чистая прибыль EBITDA", "активы обязательства капитал", "рентабельность дивиденды"]
    seen, docs = set(), []
    for q in qs:
        for d in store.search(q, col, k=5):
            cid = d.metadata.get("chunk_id")
            if cid not in seen: seen.add(cid); docs.append(d)
    ctx = "\n\n".join(d.page_content for d in docs[:15])
    raw = _ask('Извлеки показатели. СТРОГО JSON:\n[{{"name":"...","value":"...","period":"..."}}]\n\nКонтекст:\n{context}\n\nJSON:', ctx)
    try:
        c = raw.strip()
        if c.startswith("```"): c = c.split("\n",1)[1].rsplit("```",1)[0]
        return json.loads(c)
    except: return [{"name":"Результат","value":raw[:500],"period":"-"}]

def risks(col):
    return _ask("Определи риски. Категория + описание.\n\nКонтекст:\n{context}\n\nРиски:", _ctx(col, "риски угрозы неопределённость"))

def conclusions(col):
    return _ask("5-7 выводов, 1-2 предложения с цифрами.\n\nКонтекст:\n{context}\n\nВыводы:", _ctx(col, "результаты итоги достижения"))

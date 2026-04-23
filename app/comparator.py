"""Сравнение двух финансовых документов."""

import json
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from app.llm import get_llm
from app import store

def _ctx(col):
    docs = []
    for q in ["выручка прибыль результаты", "активы капитал рентабельность"]:
        docs.extend(store.search(q, col, k=6))
    return "\n\n".join(f"[{d.metadata.get('source','?')}, стр. {d.metadata.get('page','?')}]\n{d.page_content}" for d in docs[:12])

def compare(c1, c2):
    ctx1, ctx2, llm = _ctx(c1), _ctx(c2), get_llm()
    kpi_raw = (ChatPromptTemplate.from_template(
        "Сравни показатели. СТРОГО JSON:\n"
        '[{{"name":"...","doc1":"...","doc2":"...","change":"..."}}]\n\n'
        "=== ДОК 1 ===\n{ctx1}\n\n=== ДОК 2 ===\n{ctx2}\n\nJSON:"
    ) | llm | StrOutputParser()).invoke({"ctx1": ctx1, "ctx2": ctx2})
    try:
        c = kpi_raw.strip()
        if c.startswith("```"): c = c.split("\n",1)[1].rsplit("```",1)[0]
        kpi = json.loads(c)
    except: kpi = [{"name":"Ошибка","doc1":"-","doc2":"-","change":kpi_raw[:300]}]

    analysis = (ChatPromptTemplate.from_template(
        "Сравнительный анализ. Различия, тенденции, вывод. На русском, с цифрами.\n\n"
        "=== ДОК 1 ===\n{ctx1}\n\n=== ДОК 2 ===\n{ctx2}\n\nАнализ:"
    ) | llm | StrOutputParser()).invoke({"ctx1": ctx1, "ctx2": ctx2})
    return {"kpi": kpi, "analysis": analysis}

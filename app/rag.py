"""
Наивный RAG-пайплайн (baseline).
Цепочка: retriever → format → prompt → LLM → parser
"""

import time
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from app.llm import get_llm
from app import store

SYSTEM_PROMPT = (
    "Ты — ассистент для анализа финансовых документов. "
    "Отвечай ТОЛЬКО на основе контекста. Если информации нет — скажи об этом. "
    "Не выдумывай. Приводи цифры. Отвечай на русском."
)


def ask(question: str, collection: str, k: int | None = None) -> dict:
    start = time.time()
    retriever = store.get_retriever(collection, k=k)
    chain = (
        {"context": retriever | _fmt, "question": RunnablePassthrough()}
        | ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "Контекст:\n{context}\n\nВопрос: {question}")])
        | get_llm() | StrOutputParser()
    )
    answer = chain.invoke(question)
    sources = _sources(retriever.invoke(question))
    return {"answer": answer, "sources": sources, "time": round(time.time() - start, 2)}


def _fmt(docs):
    return "\n\n".join(f"[{d.metadata.get('source','?')}, стр. {d.metadata.get('page','?')}]\n{d.page_content}" for d in docs)

def _sources(docs):
    out, seen = [], set()
    for d in docs:
        k = (d.metadata.get("source",""), d.metadata.get("page",0))
        if k not in seen:
            seen.add(k)
            out.append({"source": k[0], "page": k[1], "preview": d.page_content[:200]})
    return out

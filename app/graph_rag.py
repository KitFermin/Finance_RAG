"""
Graph RAG — RAG с графом знаний.

Архитектура:
1. При индексации: LLM извлекает триплеты (субъект, предикат, объект)
   из каждого чанка → строится граф знаний (NetworkX)
2. При запросе: находим релевантные чанки (vector search)
   + обогащаем контекст связанными сущностями из графа
   → LLM генерирует ответ на расширенном контексте

Пример триплетов:
  ("Сбербанк", "выручка", "5.2 трлн руб")
  ("Сбербанк", "руководитель", "Герман Греф")
  ("чистая прибыль", "составила", "1.5 трлн руб")
  ("Сбербанк", "риск", "кредитный риск")
"""

import json
import time
import logging
import networkx as nx
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from app.llm import get_llm
from app import store

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Ты — ассистент для анализа финансовых документов. "
    "Отвечай ТОЛЬКО на основе контекста и графа знаний. "
    "Если информации нет — скажи об этом. "
    "Не выдумывай. Приводи цифры. Отвечай на русском."
)

EXTRACT_TRIPLETS_PROMPT = """\
Извлеки из текста ключевые факты в виде триплетов (субъект, предикат, объект).
Фокусируйся на финансовых данных: показатели, организации, даты, суммы, связи.

Текст:
{text}

Верни СТРОГО JSON-массив без markdown:
[{{"subject": "...", "predicate": "...", "object": "..."}}]
Максимум 10 триплетов. Только то, что есть в тексте."""

MULTI_QUERY_PROMPT = """\
Сгенерируй 3 альтернативные формулировки вопроса для поиска по финансовым документам.
Используй финансовую терминологию и синонимы.
Вопрос: {question}
Ответь по одной формулировке на строку, без нумерации."""


class KnowledgeGraph:
    """Граф знаний на основе NetworkX."""

    def __init__(self):
        self.graph = nx.DiGraph()
        self._triplets = []

    def add_triplets(self, triplets: list[dict], source_chunk_id: int = None):
        """Добавить триплеты в граф."""
        for t in triplets:
            subj = t.get("subject", "").strip().lower()
            obj = t.get("object", "").strip().lower()
            pred = t.get("predicate", "").strip()
            if subj and obj and pred:
                self.graph.add_edge(subj, obj, predicate=pred, chunk_id=source_chunk_id)
                self._triplets.append({**t, "chunk_id": source_chunk_id})

    def get_related(self, entity: str, depth: int = 2) -> list[dict]:
        """Найти связанные сущности в радиусе depth рёбер."""
        entity = entity.strip().lower()
        related = []

        # Поиск по подстроке (нечёткий матч)
        matching_nodes = [n for n in self.graph.nodes if entity in n or n in entity]

        visited = set()
        for node in matching_nodes:
            self._bfs(node, depth, visited, related)

        return related

    def _bfs(self, start: str, depth: int, visited: set, results: list):
        queue = [(start, 0)]
        while queue:
            node, d = queue.pop(0)
            if node in visited or d > depth:
                continue
            visited.add(node)

            for _, neighbor, data in self.graph.edges(node, data=True):
                results.append({
                    "subject": node,
                    "predicate": data.get("predicate", ""),
                    "object": neighbor,
                })
                if d + 1 <= depth:
                    queue.append((neighbor, d + 1))

            for neighbor, _, data in self.graph.in_edges(node, data=True):
                results.append({
                    "subject": neighbor,
                    "predicate": data.get("predicate", ""),
                    "object": node,
                })
                if d + 1 <= depth:
                    queue.append((neighbor, d + 1))

    def get_stats(self) -> dict:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "triplets": len(self._triplets),
        }

    def get_all_triplets(self) -> list[dict]:
        return self._triplets

    def to_dict(self) -> dict:
        return {
            "nodes": list(self.graph.nodes),
            "edges": [{"from": u, "to": v, **d} for u, v, d in self.graph.edges(data=True)],
        }


# Глобальный кэш графов по коллекциям
_graphs: dict[str, KnowledgeGraph] = {}


def build_graph(collection: str, progress_callback=None) -> KnowledgeGraph:
    """Построить граф знаний из коллекции документов."""
    logger.info("Построение графа знаний для %s", collection)
    kg = KnowledgeGraph()
    llm = get_llm()

    extract_chain = ChatPromptTemplate.from_template(EXTRACT_TRIPLETS_PROMPT) | llm | StrOutputParser()

    # Берём чанки с широким покрытием
    queries = [
        "финансовые результаты выручка прибыль",
        "активы обязательства капитал баланс",
        "риски стратегия руководство",
        "дивиденды инвестиции развитие",
    ]
    all_docs, seen = [], set()
    for q in queries:
        for doc in store.search(q, collection, k=8):
            cid = doc.metadata.get("chunk_id")
            if cid not in seen:
                seen.add(cid)
                all_docs.append(doc)

    total = min(len(all_docs), 20)
    for i, doc in enumerate(all_docs[:total]):
        if progress_callback:
            progress_callback(i, total, f"Обработка фрагмента {i+1}/{total}...")

        try:
            raw = extract_chain.invoke({"text": doc.page_content[:800]})
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
            triplets = json.loads(cleaned)
            kg.add_triplets(triplets, source_chunk_id=doc.metadata.get("chunk_id"))
        except Exception as e:
            logger.warning("Ошибка извлечения триплетов из чанка %d: %s", i, e)

    if progress_callback:
        progress_callback(total, total, "Граф построен!")

    _graphs[collection] = kg
    stats = kg.get_stats()
    logger.info("Граф: %d узлов, %d рёбер, %d триплетов", stats["nodes"], stats["edges"], stats["triplets"])
    return kg


def get_graph(collection: str) -> KnowledgeGraph | None:
    return _graphs.get(collection)


def ask(question: str, collection: str, k: int | None = None) -> dict:
    """
    Graph RAG: multi-query + vector search + graph enrichment.

    1. LLM генерирует 3 переформулировки вопроса
    2. Поиск чанков по каждой формулировке
    3. Извлечение ключевых сущностей из вопроса
    4. Поиск связанных фактов в графе знаний
    5. Объединение контекста: чанки + факты из графа
    6. LLM генерирует ответ
    """
    start = time.time()
    llm = get_llm()
    k = k or 5

    # --- Шаг 1: Multi-query ---
    alt_raw = (ChatPromptTemplate.from_template(MULTI_QUERY_PROMPT) | llm | StrOutputParser()).invoke({"question": question})
    all_queries = [question] + [q.strip() for q in alt_raw.strip().split("\n") if q.strip()][:3]

    # --- Шаг 2: Расширенный векторный поиск ---
    all_docs, seen_ids = [], set()
    for q in all_queries:
        for doc in store.search(q, collection, k=k):
            cid = doc.metadata.get("chunk_id")
            if cid not in seen_ids:
                seen_ids.add(cid)
                all_docs.append(doc)

    # --- Шаг 3-4: Graph enrichment ---
    graph_context = ""
    kg = _graphs.get(collection)
    if kg and kg.graph.number_of_nodes() > 0:
        # Извлекаем ключевые слова из вопроса для поиска в графе
        key_words = [w for w in question.lower().split() if len(w) > 3]
        graph_facts = []
        for word in key_words:
            related = kg.get_related(word, depth=2)
            graph_facts.extend(related)

        if graph_facts:
            # Дедупликация фактов
            unique_facts = []
            seen_facts = set()
            for f in graph_facts:
                key = (f["subject"], f["predicate"], f["object"])
                if key not in seen_facts:
                    seen_facts.add(key)
                    unique_facts.append(f)

            graph_lines = [f"  {f['subject']} → {f['predicate']} → {f['object']}" for f in unique_facts[:15]]
            graph_context = "\n\nФакты из графа знаний:\n" + "\n".join(graph_lines)

    # --- Шаг 5: Формирование контекста ---
    chunks_context = "\n\n".join(
        f"[{d.metadata.get('source','?')}, стр. {d.metadata.get('page','?')}]\n{d.page_content}"
        for d in all_docs[:k]
    )
    full_context = chunks_context + graph_context

    # --- Шаг 6: Генерация ---
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Контекст:\n{context}\n\nВопрос: {question}"),
    ])
    answer = (prompt | llm | StrOutputParser()).invoke({"context": full_context, "question": question})

    # Источники
    sources, seen_src = [], set()
    for d in all_docs[:k]:
        key = (d.metadata.get("source", ""), d.metadata.get("page", 0))
        if key not in seen_src:
            seen_src.add(key)
            sources.append({"source": key[0], "page": key[1], "preview": d.page_content[:200]})

    return {
        "answer": answer,
        "sources": sources,
        "queries_used": all_queries,
        "graph_facts_used": len(graph_context.split("\n")) - 1 if graph_context else 0,
        "chunks_found": len(all_docs),
        "time": round(time.time() - start, 2),
    }

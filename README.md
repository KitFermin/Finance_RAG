# FinRAG

Дипломный проект FinRAG — система для анализа финансовых PDF-документов на основе Graph RAG, которая позволяет строить граф знаний, извлекать сущности и показатели, отвечая на вопросы с привязкой к источникам.

---

## Что делает

**Чат по документу** — задаётся вопрос на естественном языке, система находит релевантные фрагменты и генерирует ответ. 
Два режима: наивный RAG (cosine similarity) и Graph RAG (граф знаний + multi-query).

**Граф знаний** — при загрузке документа LLM извлекает триплеты вида (Сбербанк → выручка → 5 трлн руб) и строит граф связей между сущностями. При ответе на вопрос контекст обогащается фактами из графа.

**Автоанализ** — анализ финансового документа (фича в доработке).

**NER** — извлечение сущностей (компании, люди, даты, суммы).

**Тональность** — sentiment analysis документа с визуализацией распределения по фрагментам. 

**REST API** — 14 эндпоинтов, Swagger-документация.

---

## Стек

- python 3.12
- groq api — llm (llama 3.3 70b)
- langchain — раг-цепочки (lcel)
- chromadb — хранение векторов
- networkx — граф знаний
- natasha — ner для русского
- streamlit + plotly — интерфейс
- fastapi — api

Эмбеддинги: `paraphrase-multilingual-MiniLM-L12-v2` (471мб, скачивается при первом запуске). если есть hf-токен — можно через api, если нет — локально. работает и так и так.
---

## Запуск


```bash
git clone https://github.com/your-username/finanalyzer.git
cd finanalyzer

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

echo "GROQ_API_KEY=gsk_ваш_ключ" > .env
mkdir -p uploads chroma_db

python3 -m streamlit run streamlit_app.py
```

API-ключ Groq: [console.groq.com](https://console.groq.com) → API Keys → Create.

При первом запуске скачается модель эмбеддингов (~470мб). Дальше из кэша.

---

## Структура проекта

```
app/
├── config.py        — настройки из .env
├── llm.py           — groq api
├── embeddings.py    — эмбеддинги (api + fallback)
├── pdf_loader.py    — pdf → чанки
├── store.py         — chromadb
├── rag.py           — обычный раг
├── graph_rag.py     — графовый раг (основная штука)
├── nlp.py           — ner + sentiment
├── analyzer.py      — автоанализ
├── comparator.py    — сравнение документов
├── feedback.py      — оценки + llm-as-judge
└── api.py           — fastapi
streamlit_app.py     — интерфейс
tests/               — тесты
benchmarks/          — бенчмарки
```

---

## Как работает Graph RAG

При загрузке документа можно построить граф знаний. Система берёт ~20 фрагментов из разных частей отчёта, просит llm извлечь факты в формате триплетов:

```
яндекс → выручка → 800 млрд руб
яндекс → направление → поисковые технологии
чистая прибыль → составила → 50 млрд руб
```

получается граф на ~200 узлов. при ответе на вопрос система:
1. генерирует 3 переформулировки вопроса (multi-query)
2. ищет по всем 4 формулировкам в chromadb
3. достаёт связанные факты из графа через bfs
4. собирает всё в один контекст и отправляет в llm

---

## Тесты

```bash
# тесты
python3 -m pytest tests/ -v

# бенчмарки (документ должен быть загружен)
python3 -m benchmarks.benchmark_rag
```

бенчмарки прогоняют 3 эксперимента: влияние top-k, качество по типам вопросов, сравнение обычного и графового рага. результаты в `benchmarks/results/` — csv + графики png.

---

## Конфигурация

```
GROQ_API_KEY=gsk_...
HF_API_TOKEN=hf_...
CHUNK_SIZE=500
CHUNK_OVERLAP=100
RETRIEVER_K=7
```

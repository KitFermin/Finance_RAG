"""Финансовый анализатор документов — Graph RAG."""

import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.config import settings
from app.pdf_loader import load_and_split_pdf
from app import store, rag, graph_rag, analyzer, comparator, nlp
from app.feedback import save_rating, auto_evaluate, get_stats

st.set_page_config(page_title="Финансовый анализатор", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #f8f7f4; }
    section[data-testid="stSidebar"] { background-color: #eee9e0; }
    h1,h2,h3 { color: #3d3a37; font-weight: 600; }
    .block-container { max-width: 1200px; }
    .stButton>button { background-color: #b8c5d6; color: #2c3e50; border: none; border-radius: 8px; font-weight: 500; }
    .stButton>button:hover { background-color: #a3b4c8; }
    footer { visibility: hidden; }
    .src-card { background: #f0ece4; border-left: 3px solid #b8c5d6; padding: 10px 14px; margin: 6px 0; border-radius: 4px; font-size: 0.85em; color: #555; }
    .tag { display: inline-block; padding: 3px 10px; margin: 3px; border-radius: 12px; font-size: 0.85em; }
    .tag-org { background: #d4e6f1; color: #1a5276; }
    .tag-per { background: #d5f5e3; color: #1e8449; }
    .tag-loc { background: #fdebd0; color: #935116; }
    .tag-date { background: #e8daef; color: #6c3483; }
    .tag-money { background: #fadbd8; color: #922b21; }
</style>
""", unsafe_allow_html=True)

for k in ["messages", "doc", "analysis", "ner_data", "sentiment_data", "last_result", "graph_built"]:
    if k not in st.session_state: st.session_state[k] = None
if st.session_state.messages is None: st.session_state.messages = []

# === SIDEBAR ===
with st.sidebar:
    st.markdown("### Финансовый анализатор")
    st.caption("Graph RAG для финансовых документов")
    st.markdown("---")

    uploaded = st.file_uploader("Загрузите PDF", type=["pdf"], accept_multiple_files=True)
    if uploaded and st.button("Индексировать"):
        os.makedirs(settings.upload_dir, exist_ok=True)
        for f in uploaded:
            path = os.path.join(settings.upload_dir, f.name)
            with open(path, "wb") as out: out.write(f.getbuffer())
            with st.spinner(f"Обработка {f.name}..."):
                try:
                    chunks = load_and_split_pdf(path)
                    n = store.index_documents(chunks, f.name)
                    st.success(f"{f.name} — {n} фрагментов")
                except Exception as e: st.error(str(e))

    st.markdown("---")
    collections = store.list_collections()
    if collections:
        doc = st.selectbox("Документ", collections)
        st.session_state.doc = doc
        st.caption(f"{store.collection_count(doc)} фрагментов")
        kg = graph_rag.get_graph(doc)
        if kg:
            s = kg.get_stats()
            st.caption(f"Граф: {s['nodes']} узлов, {s['edges']} связей")
        if st.button("Удалить"):
            store.delete_collection(doc)
            for k in ["doc","messages","analysis","ner_data","sentiment_data","last_result","graph_built"]:
                st.session_state[k] = None
            st.session_state.messages = []
            st.rerun()
    else:
        st.caption("Нет документов")

doc = st.session_state.doc
if not doc:
    st.markdown("<div style='text-align:center;padding:80px 0;color:#aaa;'><h2 style='font-weight:400;'>Загрузите PDF для начала работы</h2></div>", unsafe_allow_html=True)
    st.stop()

# === TABS ===
tab_chat, tab_graph, tab_analysis, tab_nlp = st.tabs(
    ["Чат", "Graph RAG", "Анализ", "NLP"]
)

# === ЧАТ (наивный RAG) ===
with tab_chat:
    st.caption("Наивный RAG — прямой поиск по векторам")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Источники"):
                    for s in msg["sources"]:
                        st.markdown(f'<div class="src-card"><b>{s["source"]}</b>, стр. {s["page"]}<br>{s["preview"]}...</div>', unsafe_allow_html=True)
    if question := st.chat_input("Вопрос (наивный RAG)"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"): st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner(""):
                try:
                    result = rag.ask(question, doc)
                    st.markdown(result["answer"])
                    st.session_state.last_result = {"q": question, "a": result["answer"]}
                    with st.expander("Источники"):
                        for s in result["sources"]:
                            st.markdown(f'<div class="src-card"><b>{s["source"]}</b>, стр. {s["page"]}<br>{s["preview"]}...</div>', unsafe_allow_html=True)
                    st.caption(f"{result['time']} сек")
                    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "sources": result["sources"]})
                except Exception as e: st.error(str(e))

    if st.session_state.last_result:
        st.markdown("---")
        cols = st.columns([3,1,1,1,1,1,2])
        cols[0].caption("Оценка:")
        for i, col in enumerate(cols[1:6], 1):
            if col.button(str(i), key=f"rate_{i}"):
                save_rating(st.session_state.last_result["q"], st.session_state.last_result["a"], i, doc)
                st.toast(f"Оценка {i} сохранена"); st.session_state.last_result = None; st.rerun()

# === GRAPH RAG ===
with tab_graph:
    st.markdown("#### Граф знаний + Multi-query RAG")

    # Построение графа
    kg = graph_rag.get_graph(doc)
    if not kg:
        st.info("Граф знаний ещё не построен для этого документа.")
        if st.button("Построить граф знаний"):
            progress = st.progress(0)
            status = st.empty()
            def cb(step, total, msg):
                progress.progress(step/total if total else 0)
                status.text(msg)
            with st.spinner(""):
                try:
                    kg = graph_rag.build_graph(doc, progress_callback=cb)
                    st.session_state.graph_built = True
                    s = kg.get_stats()
                    st.success(f"Граф построен: {s['nodes']} узлов, {s['edges']} связей, {s['triplets']} фактов")
                    st.rerun()
                except Exception as e: st.error(str(e))
    else:
        s = kg.get_stats()
        m1, m2, m3 = st.columns(3)
        m1.metric("Узлов", s["nodes"])
        m2.metric("Связей", s["edges"])
        m3.metric("Фактов", s["triplets"])

        # Визуализация графа
        with st.expander("Просмотр фактов из графа"):
            triplets = kg.get_all_triplets()[:30]
            if triplets:
                df = pd.DataFrame(triplets)
                if "chunk_id" in df.columns: df = df.drop(columns=["chunk_id"])
                df.columns = ["Субъект", "Предикат", "Объект"] if len(df.columns) == 3 else df.columns
                st.dataframe(df, use_container_width=True, hide_index=True)

        # Визуализация графа через Plotly
        with st.expander("Визуализация графа"):
            try:
                import networkx as nx
                G = kg.graph
                if G.number_of_nodes() > 0:
                    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
                    edge_x, edge_y = [], []
                    for u, v in G.edges():
                        x0, y0 = pos[u]; x1, y1 = pos[v]
                        edge_x.extend([x0, x1, None]); edge_y.extend([y0, y1, None])

                    node_x = [pos[n][0] for n in G.nodes()]
                    node_y = [pos[n][1] for n in G.nodes()]
                    node_text = [f"{n} ({G.degree(n)} связей)" for n in G.nodes()]

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode='lines', line=dict(width=0.5, color='#b8c5d6'), hoverinfo='none'))
                    fig.add_trace(go.Scatter(x=node_x, y=node_y, mode='markers+text', text=list(G.nodes()),
                        textposition="top center", textfont=dict(size=9),
                        marker=dict(size=[min(5+G.degree(n)*2, 25) for n in G.nodes()], color='#5d8aa8', line=dict(width=1, color='white')),
                        hovertext=node_text, hoverinfo='text'))
                    fig.update_layout(showlegend=False, height=500, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=0,r=0,t=0,b=0))
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e: st.caption(f"Ошибка визуализации: {e}")

        # Чат с Graph RAG
        st.markdown("---")
        st.markdown("#### Задать вопрос (Graph RAG)")
        gq = st.text_input("Вопрос", key="graph_q", placeholder="Например: Какова выручка компании?")
        if gq and st.button("Отправить (Graph RAG)"):
            with st.spinner("Graph RAG..."):
                try:
                    result = graph_rag.ask(gq, doc)
                    st.markdown(result["answer"])
                    c1, c2, c3 = st.columns(3)
                    c1.caption(f"Запросов: {len(result.get('queries_used', []))}")
                    c2.caption(f"Чанков: {result.get('chunks_found', 0)}")
                    c3.caption(f"Фактов из графа: {result.get('graph_facts_used', 0)}")
                    st.caption(f"{result['time']} сек")
                    with st.expander("Источники"):
                        for s in result["sources"]:
                            st.markdown(f'<div class="src-card"><b>{s["source"]}</b>, стр. {s["page"]}<br>{s["preview"]}...</div>', unsafe_allow_html=True)
                    with st.expander("Использованные запросы"):
                        for q in result.get("queries_used", []):
                            st.caption(f"  {q}")
                except Exception as e: st.error(str(e))

# === АНАЛИЗ ===
with tab_analysis:
    if st.button("Запустить анализ"):
        st.session_state.analysis = None
        r = {}
        with st.status("Анализ...", expanded=True) as status:
            try:
                st.write("Резюме..."); r["summary"] = analyzer.summary(doc)
                st.write("KPI..."); r["kpi"] = analyzer.extract_kpi(doc)
                st.write("Риски..."); r["risks"] = analyzer.risks(doc)
                st.write("Выводы..."); r["conclusions"] = analyzer.conclusions(doc)
                status.update(label="Готово", state="complete"); st.session_state.analysis = r
            except Exception as e: status.update(label="Ошибка", state="error"); st.error(str(e))
    if st.session_state.analysis:
        r = st.session_state.analysis
        st.markdown("#### Резюме"); st.markdown(r.get("summary","—")); st.markdown("---")
        st.markdown("#### Ключевые показатели")
        kpi = r.get("kpi", [])
        if isinstance(kpi, list) and kpi and isinstance(kpi[0], dict):
            df = pd.DataFrame(kpi); st.dataframe(df, use_container_width=True, hide_index=True)
            if "value" in df.columns:
                nums = []
                for _, row in df.iterrows():
                    try: nums.append({"name": str(row["name"])[:30], "value": float(str(row["value"]).replace(",",".").replace(" ",""))})
                    except: pass
                if nums: st.plotly_chart(px.bar(pd.DataFrame(nums), x="name", y="value", color_discrete_sequence=["#b8c5d6"]), use_container_width=True)
        st.markdown("---"); st.markdown("#### Риски"); st.markdown(r.get("risks","—"))
        st.markdown("---"); st.markdown("#### Выводы"); st.markdown(r.get("conclusions","—"))

# === NLP ===
with tab_nlp:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### NER (именованные сущности)")
        if st.button("Извлечь сущности"):
            with st.spinner("NER..."): st.session_state.ner_data = nlp.extract_entities_from_collection(doc)
        if st.session_state.ner_data:
            for key, (label, css) in {"organizations":("Организации","tag-org"),"persons":("Персоны","tag-per"),
                "locations":("Локации","tag-loc"),"dates":("Даты","tag-date"),"money":("Суммы","tag-money")}.items():
                items = st.session_state.ner_data.get(key, [])
                if items:
                    st.markdown(f"**{label}** ({len(items)})")
                    st.markdown(" ".join(f'<span class="tag {css}">{x}</span>' for x in items[:20]), unsafe_allow_html=True); st.markdown("")
    with c2:
        st.markdown("#### Тональность")
        if st.button("Анализ тональности"):
            with st.spinner("Sentiment..."):
                st.session_state.sentiment_data = {"overall": nlp.analyze_sentiment(doc), "chunks": nlp.analyze_chunk_sentiments(doc), "keywords": nlp.extract_keywords(doc)}
        if st.session_state.sentiment_data:
            ov = st.session_state.sentiment_data["overall"]
            cm = {"позитивная":"#27ae60","негативная":"#e74c3c","нейтральная":"#7f8c8d"}
            c = cm.get(ov["overall"],"#7f8c8d")
            st.markdown(f'<div style="text-align:center;padding:15px;background:{c}22;border-radius:10px;"><span style="font-size:1.3em;color:{c};font-weight:600;">{ov["overall"].upper()}</span><br><span style="font-size:2em;color:{c};">{ov["score"]:+.2f}</span></div>', unsafe_allow_html=True)
            st.caption(ov.get("details",""))
            chunks = st.session_state.sentiment_data.get("chunks",[])
            if chunks:
                sc = {"позитивная":0,"негативная":0,"нейтральная":0}
                for ch in chunks: sc[ch["sentiment"]] = sc.get(ch["sentiment"],0)+1
                st.plotly_chart(go.Figure(data=[go.Pie(labels=list(sc.keys()), values=list(sc.values()), marker=dict(colors=["#27ae60","#e74c3c","#7f8c8d"]), hole=0.4)]).update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)"), use_container_width=True)
            kw = st.session_state.sentiment_data.get("keywords",{})
            if kw:
                st.markdown("#### Ключевые слова")
                try:
                    from wordcloud import WordCloud; import matplotlib.pyplot as plt
                    wc = WordCloud(width=600,height=300,background_color="#f8f7f4",colormap="Blues",max_words=40).generate_from_frequencies(kw)
                    fig,ax = plt.subplots(figsize=(8,4)); ax.imshow(wc,interpolation="bilinear"); ax.axis("off"); fig.patch.set_facecolor("#f8f7f4"); st.pyplot(fig)
                except: st.write(dict(list(kw.items())[:20]))

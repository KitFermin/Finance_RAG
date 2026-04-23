"""
Бенчмарки RAG для таблиц главы 3 ВКР.
Запуск: python3 -m benchmarks.benchmark_rag
"""
import csv, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import store, rag, graph_rag
from app.feedback import auto_evaluate


def pause():
    time.sleep(12)


QUESTIONS = [
    {"q": "Какова чистая прибыль компании?", "type": "числовой"},
    {"q": "Какие основные направления деятельности компании?", "type": "качественный"},
    {"q": "Каковы основные риски, описанные в документе?", "type": "качественный"},
    {"q": "Какой размер активов компании?", "type": "числовой"},
    {"q": "Какова выручка компании?", "type": "числовой"},
    {"q": "Кто является руководителем компании?", "type": "фактический"},
    {"q": "Какие стратегические приоритеты у компании?", "type": "качественный"},
    {"q": "Какой рецепт пирога описан в документе?", "type": "нерелевантный"},
]


def get_col():
    cols = store.list_collections()
    if not cols:
        print("ОШИБКА: Загрузите документ через интерфейс!")
        sys.exit(1)
    print(f"Коллекция: {cols[0]}")
    return cols[0]


def save(name, headers, rows):
    os.makedirs("benchmarks/results", exist_ok=True)
    path = f"benchmarks/results/{name}"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    print(f"  Сохранено: {path}")


def bench_topk():
    print("\n=== Бенчмарк 1: Top-K ===")
    col = get_col()
    rows = []
    qs = QUESTIONS[:6]

    for k in [3, 5, 7, 10]:
        print(f"\n  k={k}...")
        tf, tr, tt = 0, 0, 0
        for q in qs:
            r = rag.ask(q["q"], col, k=k)
            pause()
            context = "\n".join(s["preview"] for s in r["sources"])
            e = auto_evaluate(q["q"], r["answer"], context)
            pause()
            tf += e["faithfulness"]
            tr += e["relevancy"]
            tt += r["time"]
            print(f"    {q['q'][:35]}... faith={e['faithfulness']}, rel={e['relevancy']}")
        n = len(qs)
        rows.append([k, round(tf/n, 2), round(tr/n, 2), round(tt/n, 2)])

    save("topk.csv", ["top_k", "faithfulness", "relevancy", "time_sec"], rows)
    print("\nИтоги Top-K:")
    for r in rows:
        print(f"  k={r[0]}: faith={r[1]}, rel={r[2]}, time={r[3]}s")


def bench_quality():
    print("\n=== Бенчмарк 2: Качество по типам ===")
    col = get_col()
    by_type = {}

    for q in QUESTIONS:
        print(f"  [{q['type']}] {q['q']}")
        r = rag.ask(q["q"], col)
        pause()
        context = "\n".join(s["preview"] for s in r["sources"])
        e = auto_evaluate(q["q"], r["answer"], context)
        pause()
        print(f"    -> faith={e['faithfulness']}, rel={e['relevancy']}")
        t = q["type"]
        if t not in by_type:
            by_type[t] = {"f": [], "r": [], "t": []}
        by_type[t]["f"].append(e["faithfulness"])
        by_type[t]["r"].append(e["relevancy"])
        by_type[t]["t"].append(r["time"])

    rows = []
    for t, d in by_type.items():
        n = len(d["f"])
        rows.append([t, n, round(sum(d["f"])/n, 2), round(sum(d["r"])/n, 2), round(sum(d["t"])/n, 2)])
    save("quality.csv", ["type", "count", "faithfulness", "relevancy", "time_sec"], rows)
    print("\nИтоги по типам:")
    for r in rows:
        print(f"  {r[0]} (n={r[1]}): faith={r[2]}, rel={r[3]}, time={r[4]}s")


def bench_naive_vs_graph():
    print("\n=== Бенчмарк 3: Наивный RAG vs Graph RAG ===")
    col = get_col()

    kg = graph_rag.get_graph(col)
    if not kg:
        print("  Построение графа знаний...")
        kg = graph_rag.build_graph(col)
        s = kg.get_stats()
        print(f"  Граф: {s['nodes']} узлов, {s['edges']} связей")

    qs = QUESTIONS[:6]
    naive_f, naive_r = [], []
    graph_f, graph_r = [], []

    for q in qs:
        print(f"\n  {q['q'][:40]}...")

        r1 = rag.ask(q["q"], col)
        pause()
        ctx1 = "\n".join(s["preview"] for s in r1["sources"])
        e1 = auto_evaluate(q["q"], r1["answer"], ctx1)
        pause()
        naive_f.append(e1["faithfulness"])
        naive_r.append(e1["relevancy"])
        print(f"    Наивный: faith={e1['faithfulness']}, rel={e1['relevancy']}")

        r2 = graph_rag.ask(q["q"], col)
        pause()
        ctx2 = "\n".join(s["preview"] for s in r2["sources"])
        e2 = auto_evaluate(q["q"], r2["answer"], ctx2)
        pause()
        graph_f.append(e2["faithfulness"])
        graph_r.append(e2["relevancy"])
        print(f"    Graph:   faith={e2['faithfulness']}, rel={e2['relevancy']}")

    n = len(qs)
    rows = [
        ["Наивный RAG", round(sum(naive_f)/n, 2), round(sum(naive_r)/n, 2)],
        ["Graph RAG", round(sum(graph_f)/n, 2), round(sum(graph_r)/n, 2)],
    ]
    save("naive_vs_graph.csv", ["method", "avg_faithfulness", "avg_relevancy"], rows)
    print("\nИтоги:")
    for r in rows:
        print(f"  {r[0]}: faith={r[1]}, rel={r[2]}")


def build_charts():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.facecolor'] = '#f8f7f4'
    plt.rcParams['figure.facecolor'] = '#f8f7f4'
    c = ['#5d8aa8', '#a2c4a2', '#c8b4a0', '#d4a0a0']

    # График 1: Top-K
    if os.path.exists("benchmarks/results/topk.csv"):
        with open("benchmarks/results/topk.csv", encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        ks = [r["top_k"] for r in data]
        faith = [float(r["faithfulness"]) for r in data]
        rel = [float(r["relevancy"]) for r in data]
        times = [float(r["time_sec"]) for r in data]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        x = np.arange(len(ks))
        w = 0.35
        ax1.bar(x - w/2, faith, w, label='Faithfulness', color=c[0])
        ax1.bar(x + w/2, rel, w, label='Relevancy', color=c[1])
        ax1.set_xticks(x)
        ax1.set_xticklabels([f'K={k}' for k in ks])
        ax1.set_ylim(0, 1.05)
        ax1.set_ylabel('Оценка')
        ax1.set_title('Влияние Top-K на качество')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)

        ax2.bar(range(len(ks)), times, color=c[2])
        ax2.set_xticks(range(len(ks)))
        ax2.set_xticklabels([f'K={k}' for k in ks])
        ax2.set_ylabel('Секунды')
        ax2.set_title('Время ответа')
        ax2.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig("benchmarks/results/topk_chart.png", dpi=150)
        plt.close()
        print("  benchmarks/results/topk_chart.png")

    # График 2: Качество по типам
    if os.path.exists("benchmarks/results/quality.csv"):
        with open("benchmarks/results/quality.csv", encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        types = [r["type"] for r in data]
        faith = [float(r["faithfulness"]) for r in data]
        rel = [float(r["relevancy"]) for r in data]

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(types))
        w = 0.35
        ax.bar(x - w/2, faith, w, label='Faithfulness', color=c[0])
        ax.bar(x + w/2, rel, w, label='Relevancy', color=c[1])
        ax.set_xticks(x)
        ax.set_xticklabels(types)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Оценка')
        ax.set_title('Качество по типам вопросов')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig("benchmarks/results/quality_chart.png", dpi=150)
        plt.close()
        print("  benchmarks/results/quality_chart.png")

    # График 3: Наивный vs Graph
    if os.path.exists("benchmarks/results/naive_vs_graph.csv"):
        with open("benchmarks/results/naive_vs_graph.csv", encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        methods = [r["method"] for r in data]
        faith = [float(r["avg_faithfulness"]) for r in data]
        rel = [float(r["avg_relevancy"]) for r in data]

        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(methods))
        w = 0.35
        b1 = ax.bar(x - w/2, faith, w, label='Faithfulness', color=c[0])
        b2 = ax.bar(x + w/2, rel, w, label='Relevancy', color=c[1])
        for b in b1:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f'{b.get_height():.2f}', ha='center', fontsize=11)
        for b in b2:
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f'{b.get_height():.2f}', ha='center', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel('Оценка')
        ax.set_title('Наивный RAG vs Graph RAG')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig("benchmarks/results/naive_vs_graph_chart.png", dpi=150)
        plt.close()
        print("  benchmarks/results/naive_vs_graph_chart.png")


if __name__ == "__main__":
    print("=" * 60)
    print("  Бенчмарки RAG-системы для ВКР")
    print("=" * 60)
    bench_topk()
    bench_quality()
    bench_naive_vs_graph()
    print("\n--- Графики ---")
    build_charts()
    print("\n" + "=" * 60)
    print("  Готово!")
    print("  CSV:     benchmarks/results/*.csv")
    print("  Графики: benchmarks/results/*.png")
    print("=" * 60)
PYEOF
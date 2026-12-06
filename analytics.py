"""Search analytics + evaluation metrics.
Streamlit app (app.py) aur FastAPI (api.py) dono isi module ko use karte hain.
Streamlit sirf UI functions ke andar import hota hai, taaki API halka rahe."""
import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

DB_PATH = Path(os.environ.get("SEARCH_DB_PATH", Path(__file__).parent / "search_engine.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS search_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    mode TEXT,
    lang TEXT,
    n_results INTEGER,
    latency_ms REAL,
    session_id TEXT,
    source TEXT DEFAULT 'app',
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS eval_set (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL UNIQUE,
    relevant TEXT NOT NULL
);
"""

# Sample documents ke liye ready-made test set (title = relevant document)
SAMPLE_EVAL = [
    ("who created python", ["Python Programming"]),
    ("recommend products to customers", ["Machine Learning"]),
    ("BERT model for search queries", ["Natural Language Processing", "Search Engine"]),
    ("spam filter for emails", ["Text Classification"]),
    ("training neural networks on GPUs", ["Deep Learning"]),
    ("ensemble of decision trees", ["Random Forest"]),
    ("Indian IT companies and Hindi research", ["AI in India"]),
    ("library for dataframes", ["Data Analysis with Pandas"]),
]


def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode = WAL")  # app + API ek saath DB use kar sakein
    return conn


def init():
    with closing(get_conn()) as conn:
        conn.executescript(SCHEMA)


# =========================================================
# SEARCH LOGGING
# =========================================================
def log_search(query, mode, n_results, latency_ms, lang="", session_id="", source="app"):
    """Analytics kabhi search ko tod nahi sakta, isliye errors ignore."""
    try:
        with closing(get_conn()) as conn:
            conn.execute(
                "INSERT INTO search_log (query, mode, lang, n_results, latency_ms, session_id, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (query.strip(), mode, lang, int(n_results), float(latency_ms), session_id, source),
            )
            conn.commit()
    except Exception:
        pass


def _read(sql, params=()):
    with closing(get_conn()) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def load_log():
    return _read("SELECT * FROM search_log ORDER BY id DESC")


def top_queries(limit=10):
    return _read("""
        SELECT LOWER(TRIM(query)) AS query, COUNT(*) AS searches,
               ROUND(AVG(n_results), 1) AS avg_results, ROUND(AVG(latency_ms), 0) AS avg_ms
        FROM search_log GROUP BY LOWER(TRIM(query))
        ORDER BY searches DESC, query LIMIT ?""", (limit,))


def zero_result_queries(limit=10):
    return _read("""
        SELECT LOWER(TRIM(query)) AS query, COUNT(*) AS searches
        FROM search_log WHERE n_results = 0
        GROUP BY LOWER(TRIM(query)) ORDER BY searches DESC LIMIT ?""", (limit,))


def daily_counts():
    return _read("SELECT DATE(created_at) AS day, COUNT(*) AS searches FROM search_log GROUP BY day ORDER BY day")


def summary():
    log = load_log()
    if log.empty:
        return {"total": 0, "unique": 0, "avg_ms": 0.0, "p95_ms": 0.0, "zero_rate": 0.0}
    q = log["query"].str.lower().str.strip()
    return {
        "total": int(len(log)),
        "unique": int(q.nunique()),
        "avg_ms": round(float(log["latency_ms"].mean()), 1),
        "p95_ms": round(float(log["latency_ms"].quantile(0.95)), 1),
        "zero_rate": round(float((log["n_results"] == 0).mean()) * 100, 1),
    }


def clear_log():
    with closing(get_conn()) as conn:
        conn.execute("DELETE FROM search_log")
        conn.commit()


# =========================================================
# EVALUATION METRICS (binary relevance, document level)
# =========================================================
def _dedupe(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def precision_at_k(ranked, relevant, k):
    return sum(d in relevant for d in ranked[:k]) / k if k else 0.0


def recall_at_k(ranked, relevant, k):
    return sum(d in relevant for d in ranked[:k]) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked, relevant):
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k):
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def add_eval(query, relevant):
    with closing(get_conn()) as conn:
        conn.execute("INSERT OR REPLACE INTO eval_set (query, relevant) VALUES (?, ?)",
                     (query.strip(), json.dumps(list(relevant))))
        conn.commit()


def list_eval():
    """[(id, query, [relevant titles])]"""
    with closing(get_conn()) as conn:
        rows = conn.execute("SELECT id, query, relevant FROM eval_set ORDER BY id").fetchall()
    return [(i, q, json.loads(r)) for i, q, r in rows]


def delete_eval(eval_id):
    with closing(get_conn()) as conn:
        conn.execute("DELETE FROM eval_set WHERE id = ?", (int(eval_id),))
        conn.commit()


def evaluate(search_fn, k=3):
    """search_fn(query) -> ranked list of document titles. Return: (per-query DataFrame, summary dict)"""
    records = []
    for _, query, relevant in list_eval():
        ranked = _dedupe(search_fn(query))
        rel = set(relevant)
        records.append({
            "query": query,
            f"P@{k}": round(precision_at_k(ranked, rel, k), 3),
            f"R@{k}": round(recall_at_k(ranked, rel, k), 3),
            "RR": round(reciprocal_rank(ranked, rel), 3),
            f"NDCG@{k}": round(ndcg_at_k(ranked, rel, k), 3),
            "top_results": ", ".join(ranked[:k]),
        })
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame, {}
    metric_cols = [c for c in frame.columns if c not in ("query", "top_results")]
    result = {c: round(float(frame[c].mean()), 3) for c in metric_cols}
    result["MRR"] = result.pop("RR")
    return frame, result


# =========================================================
# STREAMLIT UI
# =========================================================
def render_dashboard():
    import streamlit as st

    s = summary()
    if s["total"] == 0:
        st.info("Abhi koi search log nahi hui. '🔎 Search' tab mein kuch search karo.")
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total searches", s["total"])
    m2.metric("Unique queries", s["unique"])
    m3.metric("Avg latency", f"{s['avg_ms']} ms")
    m4.metric("P95 latency", f"{s['p95_ms']} ms")
    m5.metric("Zero-result rate", f"{s['zero_rate']}%")

    st.markdown("#### 🔥 Top queries")
    top = top_queries(10)
    st.bar_chart(top.set_index("query")["searches"])
    st.dataframe(top, use_container_width=True, hide_index=True)

    st.markdown("#### 🚫 Zero-result queries (yahan content ya synonyms ki kami hai)")
    zero = zero_result_queries(10)
    if zero.empty:
        st.caption("Sabhi searches ko kuch na kuch result mila. 👍")
    else:
        st.dataframe(zero, use_container_width=True, hide_index=True)

    st.markdown("#### 📈 Searches per day")
    daily = daily_counts()
    st.line_chart(daily.set_index("day")["searches"])

    log = load_log()
    c1, c2 = st.columns(2)
    c1.markdown("**Search mode**")
    c1.bar_chart(log["mode"].value_counts())
    c2.markdown("**Language**")
    c2.bar_chart(log["lang"].replace("", "n/a").value_counts())

    with st.expander("🧾 Raw log (latest 200)"):
        st.dataframe(log.head(200), use_container_width=True, hide_index=True)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download log (CSV)", log.to_csv(index=False).encode("utf-8"),
                       file_name="search_log.csv", mime="text/csv")
    if d2.button("🗑️ Clear analytics log"):
        clear_log()
        st.rerun()


def render_evaluation(search_fn, titles, modes):
    """search_fn(query, mode) -> ranked list of doc titles."""
    import streamlit as st

    st.write("Test queries banao (query + kaunse documents relevant hain), phir Precision, Recall, MRR aur NDCG naapo.")

    if st.button("📥 Load sample test set (sample documents ke liye)"):
        for q, rel in SAMPLE_EVAL:
            add_eval(q, [t for t in rel if t in titles] or rel)
        st.rerun()

    with st.form("eval_form", clear_on_submit=True):
        q = st.text_input("Test query")
        rel = st.multiselect("Relevant documents", titles)
        if st.form_submit_button("➕ Add test query") and q.strip() and rel:
            add_eval(q, rel)
            st.rerun()

    rows = list_eval()
    if not rows:
        st.info("Abhi koi test query nahi hai.")
        return

    st.dataframe(pd.DataFrame([{"id": i, "query": q, "relevant": ", ".join(r)} for i, q, r in rows]),
                 use_container_width=True, hide_index=True)
    dc1, dc2 = st.columns([3, 1])
    del_id = dc1.selectbox("Test query delete karo", [i for i, _, _ in rows],
                           format_func=lambda i: next(q for j, q, _ in rows if j == i))
    if dc2.button("Delete"):
        delete_eval(del_id)
        st.rerun()

    k = st.slider("k (top-k results)", 1, 10, 3)
    if st.button("▶️ Run evaluation"):
        summaries, details = [], {}
        with st.spinner("Evaluate ho raha hai..."):
            for m in modes:
                frame, res = evaluate(lambda query, m=m: search_fn(query, m), k)
                summaries.append({"mode": m, **res})
                details[m] = frame
        table = pd.DataFrame(summaries).set_index("mode")
        st.markdown("#### 📊 Mode comparison")
        st.dataframe(table, use_container_width=True)
        st.bar_chart(table)
        for m in modes:
            with st.expander(f"Per-query results: {m}"):
                st.dataframe(details[m], use_container_width=True, hide_index=True)
        st.caption("P@k = top-k mein relevant ka hissa | R@k = kitne relevant docs mile | "
                   "MRR = pehle sahi result ka reciprocal rank | NDCG = ranking quality (upar relevant = achha)")
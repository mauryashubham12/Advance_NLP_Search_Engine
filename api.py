"""FastAPI service.  Run:  uvicorn api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs   (Streamlit wali hi SQLite DB use karta hai)"""
import threading
import time
from contextlib import closing
from functools import lru_cache
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

import analytics

app = FastAPI(title="NLP Search API", version="1.0")
MODEL = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
analytics.init()

_lock = threading.Lock()
_state = {"version": None, "meta": [], "emb": None, "vec": None, "mat": None}


def _db_version():
    try:
        with closing(analytics.get_conn()) as conn:
            return conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks").fetchone()
    except Exception:  # app ne abhi tables nahi banaye
        return (0, 0)


def _load(version):
    with closing(analytics.get_conn()) as conn:
        rows = conn.execute("""
            SELECT c.id, c.text, c.embedding, d.id, d.title, d.category, d.author
            FROM chunks c JOIN documents d ON d.id = c.doc_id ORDER BY c.id""").fetchall()
    _state.update(version=version, meta=[], emb=None, vec=None, mat=None)
    if not rows:
        return
    _state["meta"] = [{"chunk_id": r[0], "text": r[1], "doc_id": r[3], "title": r[4],
                       "category": r[5], "author": r[6]} for r in rows]
    _state["emb"] = np.vstack([np.frombuffer(r[2], dtype="float32") for r in rows])
    vec = TfidfVectorizer(stop_words="english")
    _state["vec"], _state["mat"] = vec, vec.fit_transform([f"{r[4]}. {r[1]}" for r in rows])


def _ensure_fresh():
    """DB badli ho to index dobara banao aur search cache saaf karo."""
    version = _db_version()
    with _lock:
        if _state["version"] != version:
            _load(version)
            _cached_search.cache_clear()
    return version


@lru_cache(maxsize=1000)
def _cached_search(query, mode, k, version):
    """Cache key mein DB version hai, isliye data badalte hi purane results bekaar ho jate hain."""
    if _state["emb"] is None:
        return ()
    sem = kw = None
    if mode in ("semantic", "hybrid"):
        q = MODEL.encode([query], normalize_embeddings=True)[0].astype("float32")
        sem = np.clip(_state["emb"] @ q, 0, 1)
    if mode in ("keyword", "hybrid"):
        kw = (_state["mat"] @ _state["vec"].transform([query]).T).toarray().ravel()
    scores = sem if mode == "semantic" else kw if mode == "keyword" else 0.7 * sem + 0.3 * kw

    results, seen = [], set()
    for i in np.argsort(scores)[::-1]:
        m = _state["meta"][i]
        if scores[i] <= 0 or m["doc_id"] in seen:
            continue
        seen.add(m["doc_id"])
        results.append({**m, "score": round(float(scores[i]), 3)})
        if len(results) == k:
            break
    return tuple(results)


Mode = Literal["semantic", "keyword", "hybrid"]


@app.get("/health")
def health():
    version = _ensure_fresh()
    return {"status": "ok", "chunks": version[0], "cache": _cached_search.cache_info()._asdict()}


@app.get("/search")
def search(q: str = Query(..., min_length=1), k: int = Query(5, ge=1, le=50), mode: Mode = "hybrid"):
    version = _ensure_fresh()
    t0 = time.perf_counter()
    results = _cached_search(q.strip(), mode, k, version)
    latency = (time.perf_counter() - t0) * 1000
    analytics.log_search(q, mode, len(results), latency, source="api")
    return {"query": q, "mode": mode, "count": len(results), "latency_ms": round(latency, 2),
            "results": results}


@app.get("/analytics/summary")
def analytics_summary():
    return analytics.summary()


@app.get("/analytics/top-queries")
def top_queries(limit: int = Query(10, ge=1, le=100)):
    return analytics.top_queries(limit).to_dict("records")


class EvalRequest(BaseModel):
    k: int = 3
    mode: Mode = "hybrid"


@app.post("/evaluate")
def evaluate(req: EvalRequest):
    """analytics.eval_set ki test queries par P@k, R@k, MRR, NDCG@k."""
    version = _ensure_fresh()
    frame, result = analytics.evaluate(
        lambda q: [r["title"] for r in _cached_search(q, req.mode, 50, version)], req.k)
    if frame.empty:
        raise HTTPException(400, "eval_set khaali hai. Streamlit app ke '🧪 Evaluation' tab mein test queries add karo.")
    return {"mode": req.mode, "k": req.k, "summary": result, "per_query": frame.to_dict("records")}
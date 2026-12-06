"""Bulk dataset loader for the NLP Search Engine.

app.py wali hi SQLite DB (search_engine.db) mein bade datasets daalta hai:
chunking -> multilingual embeddings -> documents/chunks tables. Resume-safe hai:
dobara chalane par jo documents pehle se hain wo skip ho jaate hain.

Examples:
  python load_datasets.py --list
  python load_datasets.py --sources scifact nfcorpus simple_wiki squad
  python load_datasets.py --all
  python load_datasets.py --sources arxiv --arxiv-file D:\\data\\arxiv-metadata-oai-snapshot.json
  python load_datasets.py --sources ncert --ncert-dir D:\\data\\ncert
  python load_datasets.py --sources docs
  python load_datasets.py --remove-samples
  python load_datasets.py --remove ds:squad
  python load_datasets.py --stats

Zaroori: pip install datasets   (Hugging Face datasets ke liye)
"""
import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np

import analytics  # same folder: eval_set / search_log tables

DB_PATH = Path(os.environ.get("SEARCH_DB_PATH", Path(__file__).parent / "search_engine.db"))
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
WIKI_DUMP = "20231101"  # wikimedia/wikipedia config = "<dump>.<language>"

# Har source ke liye default limit = kitne NAYE documents. --limit se badal sakte ho.
# (Chhote shuru karo, phir badhao. BEIR datasets hamesha poore load hote hain, kyunki
#  evaluation ke liye relevant documents corpus mein hone chahiye.)
DEFAULT_LIMITS = {
    "simple_wiki": 3000, "hindi_wiki": 2000, "english_wiki": 2000, "squad": 2000,
    "msmarco": 3000, "agnews": 3000, "bbc": 500, "arxiv": 3000, "docs": 60,
}

DOC_SITES = {
    "pandas": "https://pandas.pydata.org/docs/user_guide/index.html",
    "scikit-learn": "https://scikit-learn.org/stable/user_guide.html",
    "python": "https://docs.python.org/3/tutorial/index.html",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, source TEXT UNIQUE,
    source_type TEXT, category TEXT, author TEXT, date TEXT,
    added_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id INTEGER NOT NULL, chunk_idx INTEGER,
    text TEXT NOT NULL, embedding BLOB, FOREIGN KEY (doc_id) REFERENCES documents(id)
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, chunk_id INTEGER NOT NULL, query TEXT,
    value INTEGER NOT NULL, session_id TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


# =========================================================
# Text helpers (app.py jaise hi, taaki chunks same format ke hon)
# =========================================================
def clean_text(text):
    return re.sub(r"\s+", " ", text or "").strip()


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text.strip()) if s.strip()]


def chunk_text(text, max_words=120, overlap=20):
    sentences = []
    for s in split_sentences(text):
        words = s.split()
        if len(words) > max_words:
            sentences += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
        else:
            sentences.append(s)
    chunks, current, count = [], [], 0
    for s in sentences:
        w = len(s.split())
        if current and count + w > max_words:
            chunks.append(" ".join(current))
            tail, tail_count = [], 0
            for prev in reversed(current):
                pw = len(prev.split())
                if tail_count + pw > overlap:
                    break
                tail.insert(0, prev)
                tail_count += pw
            current, count = tail, tail_count
        current.append(s)
        count += w
    if current:
        chunks.append(" ".join(current))
    return chunks


def first_words(text, n):
    words = clean_text(text).split()
    return " ".join(words[:n]) + ("..." if len(words) > n else "")


def short_id(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


# =========================================================
# Database + embeddings
# =========================================================
def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db():
    with closing(get_conn()) as conn:
        conn.executescript(SCHEMA)
        # Sample documents dobara na aayein (app.py 'seeded' dekhta hai)
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('seeded', '1')")
        conn.commit()
    analytics.init()


_model = None


def embed(texts):
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        print(f"Model load ho raha hai: {MODEL_NAME} ...")
        _model = SentenceTransformer(MODEL_NAME)
    return _model.encode(texts, normalize_embeddings=True, batch_size=64,
                         show_progress_bar=False).astype("float32")


def flush(conn, batch, source_type):
    """Ek batch documents ko chunks + embeddings ke saath save karta hai."""
    chunks, owners = [], []
    for i, d in enumerate(batch):
        for j, c in enumerate(chunk_text(d["text"])):
            chunks.append(c)
            owners.append((i, j))
    if not chunks:
        return 0, 0
    vectors = embed(chunks)

    doc_ids = {}
    for i, d in enumerate(batch):
        try:
            cur = conn.execute(
                "INSERT INTO documents (title, source, source_type, category, author, date) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (d["title"], d["source"], source_type, d["category"], d["author"], d["date"]))
            doc_ids[i] = cur.lastrowid
        except sqlite3.IntegrityError:  # duplicate source
            continue
    rows = [(doc_ids[i], j, chunks[k], vectors[k].tobytes())
            for k, (i, j) in enumerate(owners) if i in doc_ids]
    conn.executemany("INSERT INTO chunks (doc_id, chunk_idx, text, embedding) VALUES (?, ?, ?, ?)", rows)
    conn.commit()
    return len(doc_ids), len(rows)


def ingest(docs, prefix, category, author, limit, label, source_type="dataset", batch_docs=64):
    """docs: iterable of dict(key, title, text[, category, author]).
    limit = kitne NAYE documents add karne hain (None = sab)."""
    today = date.today().isoformat()
    total_docs = total_chunks = 0
    t0 = time.time()
    with closing(get_conn()) as conn:
        existing = {r[0] for r in conn.execute(
            "SELECT source FROM documents WHERE source LIKE ?", (f"ds:{prefix}:%",))}
        batch = []
        for d in docs:
            if limit is not None and total_docs + len(batch) >= limit:
                break
            source = f"ds:{prefix}:{d['key']}"
            text = clean_text(d["text"])
            if source in existing or len(text) < 30:
                continue
            existing.add(source)
            batch.append({"source": source, "title": clean_text(d["title"])[:200] or "Untitled",
                          "text": text, "category": d.get("category", category),
                          "author": d.get("author", author) or author, "date": today})
            if len(batch) >= batch_docs:
                n_d, n_c = flush(conn, batch, source_type)
                total_docs += n_d
                total_chunks += n_c
                batch = []
                rate = total_chunks / max(time.time() - t0, 1e-9)
                print(f"  [{label}] {total_docs} docs, {total_chunks} chunks  ({rate:.0f} chunks/s)")
        if batch:
            n_d, n_c = flush(conn, batch, source_type)
            total_docs += n_d
            total_chunks += n_c
    print(f"✅ {label}: {total_docs} naye documents ({total_chunks} chunks) add hue, "
          f"{time.time() - t0:.0f} sec.")
    return total_docs


# =========================================================
# Dataset readers (har ek dict(key, title, text, ...) yield karta hai)
# =========================================================
def hf_load(name, config=None, split="train", streaming=False):
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("`datasets` install nahi hai. Run: pip install datasets")
    return load_dataset(name, config, split=split, streaming=streaming)


def first_split(dataset_dict, prefer=("test", "train", "validation")):
    """DatasetDict se ek split chunta hai (naam alag-alag ho sakte hain)."""
    for name in prefer:
        if name in dataset_dict:
            return dataset_dict[name]
    return dataset_dict[list(dataset_dict.keys())[0]]


def read_wiki(language, max_words):
    ds = hf_load("wikimedia/wikipedia", f"{WIKI_DUMP}.{language}", streaming=True)
    for row in ds:
        yield {"key": row["id"], "title": row["title"],
               "text": " ".join(clean_text(row["text"]).split()[:max_words])}


def read_squad():
    seen = set()
    for row in hf_load("rajpurkar/squad", split="train"):
        key = short_id(row["context"])
        if key in seen:
            continue
        seen.add(key)
        yield {"key": key, "title": row["title"].replace("_", " "), "text": row["context"]}


def read_msmarco():
    for row in hf_load("microsoft/ms_marco", "v1.1", split="train", streaming=True):
        for p in row["passages"]["passage_text"]:
            yield {"key": short_id(p), "title": "MS MARCO: " + first_words(p, 8), "text": p}


def read_agnews():
    names = ["World", "Sports", "Business", "Sci/Tech"]
    for i, row in enumerate(hf_load("fancyzhx/ag_news", split="train")):
        yield {"key": str(i), "title": first_words(row["text"], 10), "text": row["text"],
               "category": "News/" + names[row["label"]]}


def read_bbc():
    ds = hf_load("SetFit/bbc-news", split="train")
    for i, row in enumerate(ds):
        yield {"key": str(i), "title": first_words(row["text"], 10), "text": row["text"],
               "category": "News/" + str(row.get("label_text", "BBC")).title()}


def read_arxiv(path):
    """Kaggle 'Cornell-University/arxiv' ki arxiv-metadata-oai-snapshot.json (JSON lines)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            cat = (r.get("categories") or "misc").split()[0].split(".")[0]
            yield {"key": r["id"], "title": clean_text(r.get("title", "")),
                   "text": clean_text(r.get("abstract", "")), "category": f"arXiv/{cat}",
                   "author": clean_text(r.get("authors", ""))[:80]}


def read_ncert(folder, pages_per_doc=5):
    try:
        from pypdf import PdfReader
    except ImportError:
        sys.exit("`pypdf` install nahi hai. Run: pip install pypdf")
    pdfs = sorted(Path(folder).rglob("*.pdf"))
    if not pdfs:
        sys.exit(f"{folder} mein koi PDF nahi mila.")
    for pdf in pdfs:
        try:
            reader = PdfReader(str(pdf))
        except Exception as e:
            print(f"⚠️ {pdf.name}: {e}")
            continue
        n = len(reader.pages)
        for start in range(0, n, pages_per_doc):
            text = " ".join((reader.pages[i].extract_text() or "")
                            for i in range(start, min(start + pages_per_doc, n)))
            yield {"key": f"{pdf.stem}:{start}", "title": f"{pdf.stem} (pages {start + 1}-{min(start + pages_per_doc, n)})",
                   "text": text}


def read_docs(site_name, start_url, max_pages, delay=0.5):
    """Official docs ka chhota crawler: same domain + same folder, robots.txt ka dhyan rakhta hai."""
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        sys.exit("Run: pip install requests beautifulsoup4")
    from urllib import robotparser
    from urllib.parse import urldefrag, urljoin, urlparse

    headers = {"User-Agent": "Mozilla/5.0 (compatible; NLPSearchBot/1.0)"}
    p = urlparse(start_url)
    prefix_path = p.path.rsplit("/", 1)[0] + "/"
    robots = robotparser.RobotFileParser()
    try:
        robots.parse(requests.get(f"{p.scheme}://{p.netloc}/robots.txt", headers=headers, timeout=5).text.splitlines())
    except Exception:
        robots = None

    queue, seen, pages = [start_url], set(), 0
    while queue and pages < max_pages:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        if robots is not None and not robots.can_fetch(headers["User-Agent"], url):
            continue
        try:
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code != 200 or "text/html" not in r.headers.get("Content-Type", ""):
                continue
            soup = BeautifulSoup(r.text, "html.parser")
        except Exception:
            continue
        for tag in soup(["script", "style", "nav", "footer", "aside", "form", "svg"]):
            tag.decompose()
        root = soup.find("main") or soup.find("article") or soup.body or soup
        blocks = [e.get_text(" ", strip=True) for e in root.find_all(["h1", "h2", "h3", "p", "li"])]
        text = " ".join(b if b.endswith((".", "!", "?")) else b + "." for b in blocks if len(b) > 20)
        title = soup.title.get_text(strip=True) if soup.title else url
        pages += 1
        yield {"key": url, "title": title, "text": text, "category": f"Docs/{site_name}", "author": p.netloc}
        for a in soup.find_all("a", href=True):
            link = urldefrag(urljoin(url, a["href"]))[0]
            lp = urlparse(link)
            if (lp.netloc == p.netloc and lp.path.startswith(prefix_path) and link not in seen
                    and not lp.path.lower().endswith((".pdf", ".zip", ".png", ".jpg", ".svg"))):
                queue.append(link)
        time.sleep(delay)


# =========================================================
# BEIR (SciFact, NFCorpus): corpus + evaluation test set
# =========================================================
def beir_title(row):
    title = clean_text(row.get("title", ""))
    return title or first_words(row.get("text", ""), 8)


def load_beir(name, eval_queries):
    """mteb/<name> se corpus (poora) load karta hai, aur queries+qrels ko Evaluation tab ke
    eval_set mein daalta hai (relevant = documents ke titles)."""
    from datasets import load_dataset
    repo = f"mteb/{name}"
    corpus = first_split(load_dataset(repo, "corpus"))
    titles = {}
    docs = []
    for row in corpus:
        rid = str(row.get("_id", row.get("id")))
        titles[rid] = beir_title(row)
        docs.append({"key": rid, "title": titles[rid], "text": row.get("text", "")})
    ingest(docs, name, name.title(), "BEIR", None, name)

    queries = {str(r.get("_id", r.get("id"))): r["text"] for r in first_split(load_dataset(repo, "queries"))}
    relevant = {}
    for r in first_split(load_dataset(repo, "default")):
        if float(r.get("score", 1)) > 0:
            tid = titles.get(str(r["corpus-id"]))
            if tid:
                relevant.setdefault(str(r["query-id"]), set()).add(tid)
    added = 0
    for qid, rel in relevant.items():
        if qid in queries and added < eval_queries:
            analytics.add_eval(queries[qid], sorted(rel))
            added += 1
    print(f"🧪 {name}: {added} evaluation queries eval_set mein jodi gayin.")


# =========================================================
# Maintenance
# =========================================================
def remove_where(where, params):
    with closing(get_conn()) as conn:
        ids = [r[0] for r in conn.execute(f"SELECT id FROM documents WHERE {where}", params)]
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            q = ",".join("?" * len(part))
            conn.execute(f"DELETE FROM feedback WHERE chunk_id IN (SELECT id FROM chunks WHERE doc_id IN ({q}))", part)
            conn.execute(f"DELETE FROM chunks WHERE doc_id IN ({q})", part)
            conn.execute(f"DELETE FROM documents WHERE id IN ({q})", part)
        conn.commit()
    return len(ids)


def show_stats():
    with closing(get_conn()) as conn:
        rows = conn.execute("""
            SELECT d.source_type, d.category, COUNT(DISTINCT d.id), COUNT(c.id)
            FROM documents d LEFT JOIN chunks c ON c.doc_id = d.id
            GROUP BY d.source_type, d.category ORDER BY 4 DESC""").fetchall()
        n_eval = conn.execute("SELECT COUNT(*) FROM eval_set").fetchone()[0] \
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='eval_set'").fetchone() else 0
    print(f"DB: {DB_PATH}")
    print(f"{'type':<9} {'category':<28} {'docs':>8} {'chunks':>9}")
    for t, c, nd, nc in rows:
        print(f"{t:<9} {str(c)[:28]:<28} {nd:>8} {nc:>9}")
    print(f"Total docs: {sum(r[2] for r in rows)} | chunks: {sum(r[3] for r in rows)} | eval queries: {n_eval}")


# =========================================================
# CLI
# =========================================================
SOURCE_HELP = {
    "simple_wiki": "Simple English Wikipedia (HF wikimedia/wikipedia)",
    "hindi_wiki": "Hindi Wikipedia",
    "english_wiki": "English Wikipedia (sirf subset; poora bahut bada hai)",
    "squad": "SQuAD v1.1 paragraphs (rajpurkar/squad)",
    "scifact": "BEIR SciFact + eval queries",
    "nfcorpus": "BEIR NFCorpus + eval queries",
    "msmarco": "MS MARCO passages (subset)",
    "agnews": "AG News",
    "bbc": "BBC News",
    "arxiv": "arXiv abstracts (--arxiv-file chahiye, Kaggle se download)",
    "ncert": "NCERT PDFs (--ncert-dir chahiye)",
    "docs": "Official docs crawl: pandas, scikit-learn, Python tutorial",
}


def main():
    ap = argparse.ArgumentParser(description="NLP Search Engine bulk dataset loader")
    ap.add_argument("--sources", nargs="*", default=[], choices=list(SOURCE_HELP), help="kaunse datasets")
    ap.add_argument("--all", action="store_true", help="arxiv aur ncert ko chhodkar sab (unke liye path do)")
    ap.add_argument("--limit", type=int, help="har source ke liye kitne NAYE documents (default alag-alag)")
    ap.add_argument("--max-words", type=int, default=250, help="Wikipedia article ke pehle kitne words")
    ap.add_argument("--eval-queries", type=int, default=100, help="BEIR se kitni test queries")
    ap.add_argument("--arxiv-file")
    ap.add_argument("--ncert-dir")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--remove", metavar="PREFIX", help="jaise ds:squad -> us dataset ke documents hatao")
    ap.add_argument("--remove-samples", action="store_true", help="10 sample documents hatao")
    args = ap.parse_args()

    if args.list:
        for k, v in SOURCE_HELP.items():
            print(f"  {k:<13} {v}   [default limit: {DEFAULT_LIMITS.get(k, 'poora')}]")
        return

    init_db()
    if args.stats:
        return show_stats()
    if args.remove_samples:
        print(f"🗑️ {remove_where('source_type = ?', ('sample',))} sample documents hataye.")
        return
    if args.remove:
        print(f"🗑️ {remove_where('source LIKE ?', (args.remove + ':%',))} documents hataye.")
        return

    chosen = list(args.sources)
    if args.all:
        chosen += [s for s in SOURCE_HELP if s not in ("arxiv", "ncert") and s not in chosen]
    if not chosen:
        ap.error("--sources ya --all do (list dekhne ke liye --list)")

    def lim(name):
        return args.limit if args.limit else DEFAULT_LIMITS.get(name)

    for s in chosen:
        print(f"\n=== {s}: {SOURCE_HELP[s]} ===")
        try:
            if s == "simple_wiki":
                ingest(read_wiki("simple", args.max_words), "simplewiki", "Wikipedia (Simple English)", "Wikipedia", lim(s), s)
            elif s == "hindi_wiki":
                ingest(read_wiki("hi", args.max_words), "hiwiki", "Wikipedia (Hindi)", "Wikipedia", lim(s), s)
            elif s == "english_wiki":
                ingest(read_wiki("en", args.max_words), "enwiki", "Wikipedia (English)", "Wikipedia", lim(s), s)
            elif s == "squad":
                ingest(read_squad(), "squad", "SQuAD", "SQuAD v1.1", lim(s), s)
            elif s in ("scifact", "nfcorpus"):
                load_beir(s, args.eval_queries)
            elif s == "msmarco":
                ingest(read_msmarco(), "msmarco", "MS MARCO", "MS MARCO", lim(s), s)
            elif s == "agnews":
                ingest(read_agnews(), "agnews", "News", "AG News", lim(s), s)
            elif s == "bbc":
                ingest(read_bbc(), "bbc", "News", "BBC News", lim(s), s)
            elif s == "arxiv":
                if not args.arxiv_file:
                    print("⚠️ --arxiv-file do (Kaggle: Cornell-University/arxiv -> arxiv-metadata-oai-snapshot.json)")
                    continue
                ingest(read_arxiv(args.arxiv_file), "arxiv", "arXiv", "arXiv", lim(s), s)
            elif s == "ncert":
                if not args.ncert_dir:
                    print("⚠️ --ncert-dir do (PDF files wala folder)")
                    continue
                ingest(read_ncert(args.ncert_dir), "ncert", "NCERT", "NCERT", None, s, source_type="upload")
            elif s == "docs":
                for name, url in DOC_SITES.items():
                    ingest(read_docs(name, url, lim(s)), f"docs-{name}", f"Docs/{name}", name, None, f"docs:{name}",
                           source_type="web")
        except KeyboardInterrupt:
            print("\n⏹️ Rok diya. Jo save ho chuka hai wo safe hai; dobara chalane par aage se shuru hoga.")
            break
        except Exception as e:
            print(f"❌ {s}: {e}\n   (dataset ka naam/config badla ho sakta hai, ya internet check karo)")

    print()
    show_stats()


if __name__ == "__main__":
    main()
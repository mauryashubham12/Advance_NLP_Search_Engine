FROM python:3.11-slim
WORKDIR /NLP_Srearch_engineen
ENV PYTHONUNBUFFERED=1 HF_HOME=/models SEARCH_DB_PATH=/data/search_engine.db

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Models image mein hi download ho jaate hain (cold start fast)
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('paraphrase-multilingual-MiniLM-L12-v2')" \
 && python -c "from transformers import AutoTokenizer as T, AutoModelForQuestionAnswering as M; n='distilbert-base-cased-distilled-squad'; T.from_pretrained(n); M.from_pretrained(n)"

COPY app.py analytics.py api.py ./
RUN mkdir -p /data
EXPOSE 8501 8000
CMD ["streamlit", "run", "NLP_Srearch_engineen.py", "--server.port=8501", "--server.address=0.0.0.0"]
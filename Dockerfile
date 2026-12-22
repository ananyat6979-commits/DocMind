# syntax=docker/dockerfile:1
FROM python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    DOCMIND_HOME=/data \
    HF_HOME=/opt/hf

WORKDIR /app

# CPU-only torch first. The default wheel drags in ~2 GB of CUDA libraries that are useless here.
COPY locks/cpu-linux-py311.txt /app/locks/cpu-linux-py311.txt
RUN pip install --require-hashes -r /app/locks/cpu-linux-py311.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY locks/postgres.txt /app/locks/postgres.txt
RUN pip install --require-hashes -r /app/locks/postgres.txt

COPY locks/telemetry.txt /app/locks/telemetry.txt
RUN pip install --require-hashes -r /app/locks/telemetry.txt

COPY requirements.txt .


# Bake the retrieval and attribution models INTO the image. Nothing is downloaded at start-up,
# it works offline, and the /data volume can never hide them (HF_HOME is outside /data).
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('intfloat/multilingual-e5-small', revision='614241f622f53c4eeff9890bdc4f31cfecc418b3'); SentenceTransformer('BAAI/bge-small-en-v1.5', revision='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a')"
RUN python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; m='typeform/distilbert-base-uncased-mnli'; r='cfa538a0fddbbd978fefe8966c1aeff7ad409c90'; AutoTokenizer.from_pretrained(m, revision=r); AutoModelForSequenceClassification.from_pretrained(m, revision=r)"
ENV HF_HUB_OFFLINE=1

COPY docmind ./docmind
COPY app.py ./
COPY scripts ./scripts
COPY .streamlit ./.streamlit
COPY static ./static

# Run as a non-root user. Persistent application state lives under /data.
# Application source and baked model files retain root ownership.
RUN useradd --create-home --uid 10001 docmind \
 && mkdir -p /data \
 && chown docmind:docmind /data
USER docmind
EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health').read() == b'ok' else 1)"

# Configure proxy origins explicitly; access authentication and browser protections remain enabled.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.enableCORS=true", "--server.enableXsrfProtection=true"]

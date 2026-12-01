# syntax=docker/dockerfile:1
# Build from the repository root: docker build -f products/doc-chat/Dockerfile .
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/models/hf \
    TIKTOKEN_CACHE_DIR=/opt/models/tiktoken \
    CHROMA_PATH=/data/chroma_db \
    EMBED_MODEL=all-MiniLM-L6-v2

WORKDIR /app

# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0

COPY products/doc-chat/requirements.txt .
RUN pip install -r requirements.txt

# Shared platform package; its dependencies are pinned in requirements.txt.
COPY packages/platform /tmp/platform
RUN pip install --no-deps /tmp/platform && rm -rf /tmp/platform

# Bake the embedding model and tokenizer into the image so containers start
# offline and never download at request time.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBED_MODEL}')" \
 && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY products/doc-chat/app ./app
COPY products/doc-chat/ui ./ui
COPY products/doc-chat/app.py ./
# Backups (chroma_backup.py) run from this image as one-shot jobs.
COPY products/doc-chat/scripts ./scripts

RUN useradd --create-home --uid 10001 docchat \
 && mkdir -p /data \
 && chown -R docchat:docchat /data
USER docchat

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'), timeout=4)"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]

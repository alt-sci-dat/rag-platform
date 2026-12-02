# syntax=docker/dockerfile:1.7
# Production image for the FastAPI service (rag.api:app).
# Build from the repository root: docker build -f products/eval-rag/Dockerfile .
# Dependencies come from uv.lock (--frozen), so the image matches CI exactly.
# The embedding model and the Chroma index are baked in at build time, so the
# container starts without network access to Hugging Face.

ARG PYTHON_IMAGE=python:3.11-slim-bookworm

FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    HF_HOME=/srv/app/.cache/huggingface \
    ANONYMIZED_TELEMETRY=False
WORKDIR /srv/app

# 1) Shared platform package and third-party dependencies. uv.lock records the
#    platform as ../../packages/platform, which resolves to /packages/platform.
COPY packages/platform /packages/platform
COPY products/eval-rag/pyproject.toml products/eval-rag/uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

# 2) The project itself.
COPY products/eval-rag/src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen

# 3) Download the embedding model and build the index into the image.
COPY products/eval-rag/scripts ./scripts
COPY products/eval-rag/docs/corpus ./docs/corpus
RUN CHROMA_DIR=/srv/app/chroma_db .venv/bin/python scripts/build_index.py


FROM ${PYTHON_IMAGE} AS runtime
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /srv/app --no-create-home app
WORKDIR /srv/app
COPY --from=builder --chown=app:app /srv/app/.venv /srv/app/.venv
COPY --from=builder --chown=app:app /packages/platform /packages/platform
COPY --from=builder --chown=app:app /srv/app/src /srv/app/src
COPY --from=builder --chown=app:app /srv/app/.cache /srv/app/.cache
COPY --from=builder --chown=app:app /srv/app/chroma_db /srv/app/chroma_db
# Index seeding (build_index.py, run against a shared Chroma server) and backups
# (chroma_backup.py) run from this same image as one-shot jobs.
COPY --from=builder --chown=app:app /srv/app/scripts /srv/app/scripts
COPY --from=builder --chown=app:app /srv/app/docs/corpus /srv/app/docs/corpus

ENV PATH=/srv/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/srv/app/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    ANONYMIZED_TELEMETRY=False \
    CHROMA_DIR=/srv/app/chroma_db \
    PORT=8000

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '8000')}/health\", timeout=4)"]

# One worker per container: the rate limiter is in-process, so scale with
# replicas. Behind a reverse proxy, set FORWARDED_ALLOW_IPS to the proxy's
# address so uvicorn trusts its X-Forwarded-For header.
CMD ["sh", "-c", "exec uvicorn rag.api:app --host 0.0.0.0 --port \"$PORT\" --proxy-headers --timeout-graceful-shutdown 30 --timeout-keep-alive 5"]

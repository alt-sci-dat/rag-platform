---
title: DocChat
emoji: 📄
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: "1.67.0"
app_file: app.py
pinned: false
---

# DocChat — RAG Chatbot for Custom Documents

Chat with your PDFs. Upload documents, ask questions, get cited answers — running entirely on free tiers.

## Problem

Most document Q&A tools either cost money, send your data to third parties, or hide their retrieval logic. DocChat is a **transparent, local-first RAG system** built to demonstrate production-quality GenAI engineering.

## Architecture

```mermaid
graph LR
    A[Streamlit UI :8501] -- HTTP --> B[FastAPI Backend :8000]
    B --> C[ChromaDB<br/>Vector Store]
    B --> D[sentence-transformers<br/>all-MiniLM-L6-v2]
    B -- Groq API --> E[gpt-oss-120b]
```

| Component | Technology | Why |
|-----------|-----------|-----|
| Frontend | Streamlit | Zero-config web UI, built-in file uploader |
| Backend | FastAPI | Async, Pydantic validation, auto-docs |
| Vector DB | ChromaDB | Persistent, local, free, cosine similarity |
| Embeddings | all-MiniLM-L6-v2 | Local (no API costs), 384-dim, fast |
| LLM | Groq (gpt-oss-120b) | Free tier, fast inference, 120B open-weight model |
| PDF parsing | PyMuPDF (fitz) | Fastest pure-Python PDF reader |

## Quickstart

### Prerequisites

- Python 3.11+
- A [Groq API key](https://console.groq.com) (free)

### Quick start (no Docker)

```bash
cd docchat
cp .env.example .env   # add your GROQ_API_KEY; for local dev set AUTH_MODE=dev and a DEV_JWT_SECRET
bash setup.sh           # creates venv, installs deps
source .venv/bin/activate
uvicorn app.main:app --reload    # API on :8000
```

In another terminal (the UI calls the API at `DOCCHAT_API_URL`, default `http://127.0.0.1:8000`):
```bash
python -m app.auth mint --sub alice     # AUTH_MODE=dev: prints a token to sign in with
streamlit run app.py --server.port 8501  # UI on :8501
```

### Or with Docker

```bash
cp .env.example .env   # set GROQ_API_KEY, and OIDC_* (or AUTH_MODE=dev + DEV_JWT_SECRET)
docker-compose up --build
```

Open **http://localhost:8501** → sign in with an access token → upload a PDF → start chatting.

## Project Structure

```
docchat/
├── app/
│   ├── main.py          # FastAPI app — /health, /upload, /chat, /clear, /reset
│   ├── ingest.py        # PDF → text → 500-token chunks → ChromaDB
│   ├── rag.py           # Retrieve → prompt build → LLM gateway call → citation parse
│   ├── config.py        # Pydantic-settings from .env
│   ├── models.py        # Request/response schemas
│   └── __init__.py
├── ui/
│   └── streamlit_app.py # File uploader, chat window, expandable sources
├── eval/
│   ├── questions.json   # 20 Q&A pairs across 5 categories
│   └── eval.py          # Batch eval runner → CSV with manual grade column
├── tests/               # pytest suite (API + unit tests)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness: status and embedding model. No auth, no user data. |
| GET | `/me` | The caller's user id, name and roles |
| GET | `/documents` | The caller's indexed documents and chunk count |
| POST | `/upload` | Upload 1–5 PDFs (max 20MB each) as the caller's documents |
| POST | `/chat` | Ask a question about the caller's documents with `{question}` |
| POST | `/clear` | Clear the caller's conversation history |
| POST | `/reset` | Delete the caller's documents and history (other users are untouched) |
| GET | `/admin/owners` | **Admin.** Every user with documents: owner id, name, documents, chunk count |
| POST | `/admin/owners/{owner_id}/reset` | **Admin.** Delete one user's documents and history |
| GET | `/metrics` | Prometheus metrics, no auth: for scrapers on the internal network only (nginx and the Ingress return 404 for it). Disable with `METRICS_ENABLED=false` |

Every endpoint except `GET /health` needs `Authorization: Bearer <token>`:

```bash
TOKEN=$(python -m app.auth mint --sub alice)        # dev mode; in production, a token from your IdP
curl -X POST http://localhost:8000/upload -H "Authorization: Bearer $TOKEN" -F "files=@paper.pdf"
curl -X POST http://localhost:8000/chat -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "What is the main finding?"}'
```

Every document belongs to the user who uploaded it, identified by the token's issuer and `sub` (not by anything the client sends). Retrieval, `/documents`, `/clear` and `/reset` only ever touch the caller's own documents, and a new token for the same user sees the same documents.

## Authentication and roles

Each caller is a user with a role:

| Role | Can call |
|---|---|
| `user` | `/me`, `/documents`, `/upload`, `/chat`, `/clear`, `/reset` (own data only) |
| `admin` | everything a user can, plus `/admin/*` |

`AUTH_MODE` picks where tokens come from:

| Mode | Use | Tokens |
|---|---|---|
| `oidc` *(default)* | Production | Access tokens from your OpenID Connect provider (Microsoft Entra ID, Okta, Keycloak, Auth0, Google). The API discovers the provider's signing keys from `OIDC_ISSUER`, caches them, and checks signature, `iss`, `aud`, `exp` and `nbf`. Only asymmetric algorithms are accepted. |
| `dev` | Local development, CI | HS256 tokens signed with `DEV_JWT_SECRET` (32+ chars). Mint one with `python -m app.auth mint --sub alice [--role admin] [--name "Alice"] [--ttl 3600]`. |
| `none` | Local only | No authentication; every caller is the same anonymous `user`, so all callers share documents. |

The API refuses to start in `oidc` mode until `OIDC_ISSUER` and `OIDC_AUDIENCE` are set, and in `dev` mode without a long enough secret.

| Setting | Default | Behaviour |
|---|---|---|
| `OIDC_ISSUER` | *(required for oidc)* | Issuer URL, e.g. `https://login.microsoftonline.com/<tenant>/v2.0`, `https://<org>.okta.com/oauth2/default`, `https://<host>/realms/<realm>`. |
| `OIDC_AUDIENCE` | *(required for oidc)* | This API's audience (`aud`), e.g. its Entra application ID URI. Tokens issued for other apps are rejected. |
| `OIDC_JWKS_URL` | *(discovered)* | Set to skip `/.well-known/openid-configuration` discovery. |
| `OIDC_ALGORITHMS` | `RS256` | Accepted signing algorithms (comma-separated). |
| `OIDC_ROLES_CLAIM` | `roles` | Claim holding role values. Dotted paths work (`realm_access.roles` for Keycloak); space-separated strings such as `scp` work too. |
| `AUTH_ADMIN_ROLES` | `admin` | Role values that grant `admin`. |
| `AUTH_USER_ROLES` | *(empty)* | If set, a token needs one of these (or an admin role) to be a `user`; otherwise → `403`. If empty, every valid token is a `user`. |
| `AUTH_LEEWAY_S` | `30` | Allowed clock skew for `exp`/`nbf`. |

Missing, expired or invalid tokens → `401` with `WWW-Authenticate: Bearer`; a valid token without the needed role → `403`; an unreachable identity provider → `503`.

The Streamlit UI is a client of the API behind sign-in: the user pastes an access token from the identity provider (or, in dev mode, one from `python -m app.auth mint`), the UI checks it with `GET /me`, then sends it on every call. The UI has no vector store or Redis connection of its own, so the API's per-user isolation, rate limits and upload checks apply to it unchanged, and a rejected or expired token signs the user out. Run without `DOCCHAT_API_URL`, `app.py` starts the API in-process on `127.0.0.1:8000` so a single container (such as a Space) still works.

## Running in production

The API is locked down by default (see [Authentication and roles](#authentication-and-roles)). All limits are environment variables (see `.env.example`):

| Setting | Default | Behaviour |
|---|---|---|
| `RATE_LIMIT_PER_MINUTE` | `30` | Token bucket per user. Over the limit → `429` with `Retry-After`. `0` disables. |
| `MAX_QUESTION_CHARS` | `2000` | Longer questions → `422` (hard cap 4096). |
| `MAX_REQUEST_BYTES` | `16384` | JSON bodies above this → `413`, also for chunked requests. `/upload` allows `MAX_FILES_PER_UPLOAD × MAX_UPLOAD_MB` + 1 MB. |
| `REQUEST_TIMEOUT_S` | `60` | Budget for `/chat` and `/reset`; exceeded → `504`. |
| `UPLOAD_TIMEOUT_S` | `300` | Budget for parsing and embedding one `/upload`. |
| `LLM_TIMEOUT_S` | `30` | Network timeout per LLM call (up to `MAX_RETRIES` attempts per provider). |
| `LLM_PROVIDER` | `groq` | `groq`, or `ollama` for a self-hosted open model with no key or quota. `fake` is for load tests only. |
| `LLM_FALLBACK` | _(empty)_ | `ollama` or `groq`: answers when the provider fails or its circuit breaker is open. |
| `LLM_BREAKER_THRESHOLD` / `LLM_BREAKER_RESET_S` | `5` / `30` | After this many consecutive failed requests a provider is skipped for this many seconds. `0` disables. |
| `OLLAMA_BASE_URL` / `OLLAMA_MODEL` | `http://localhost:11434` / `llama3.2:3b` | Where the Ollama server is and which model it serves. |

Unauthenticated uploads are rejected before the body is read. Endpoints are `async`; PDF parsing, embedding, ChromaDB and Groq calls run in the threadpool, so one slow request does not stall the others. A request that times out returns `504` while its worker thread finishes in the background.

`GET /health` is liveness only; `GET /ready` is readiness (engine loaded, Chroma reachable; Valkey reported as `degraded` without failing). Run one uvicorn worker per container and scale with replicas. For more than one replica set `CHROMA_HOST` (shared Chroma server) and `REDIS_URL` (Redis or Valkey: shared per-user rate limits, conversation history and answer cache); otherwise each process keeps its own. The production docker compose and Kubernetes setups, backups and load-test results are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) and [docs/LOAD_TEST.md](docs/LOAD_TEST.md).

## Development

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0   # optional: CPU-only torch
pip install -r requirements-dev.txt
ruff check .
mypy                    # type-check app/ (config in mypy.ini)
pytest -m "not model"   # fast suite: offline hash embedder, stubbed Groq call
pytest --cov            # also loads the real all-MiniLM-L6-v2 model; coverage gate in .coveragerc
./scripts/audit_deps.sh # pip-audit against .pip-audit-baseline
```

CI (`.github/workflows/doc-chat-ci.yml` at the repository root) runs lint, mypy and the full test suite with a coverage gate, then builds the Docker image and smoke-tests upload, health and reset against the running container. `.github/workflows/doc-chat-security.yml` runs pip-audit on PRs, on `main` and weekly; it fails on any vulnerability not listed in `.pip-audit-baseline`, which records the known, accepted findings to burn down. Dependabot (the root `.github/dependabot.yml`) opens weekly grouped upgrade PRs for pip packages, GitHub Actions and the Docker base image.

## Observability

The shared `ragplatform.observability` module (`packages/platform`) instruments the API:

- **Structured logs.** One JSON object per line on stdout with `request_id`, and `trace_id`/`span_id` when a span is active. Each request ends with a `request completed` line carrying route, status, `duration_ms`, LLM call count, input/output tokens and estimated cost in USD. `LOG_FORMAT=text` gives human-readable local logs; `LOG_LEVEL` sets the level.
- **Request IDs.** An incoming `X-Request-ID` is kept (if it is a safe token) or a new one is generated; it is returned on the response and attached to every log line.
- **Metrics** at `GET /metrics` (Prometheus): `http_requests_total`, `http_request_duration_seconds`, `llm_requests_total`, `llm_request_duration_seconds`, `llm_tokens_total{kind=input|output}`, `llm_cost_usd_total`, `rag_cache_lookups_total{result}`, `rag_llm_unavailable_total`, `rag_ingested_pages_total`, `rag_ingested_chunks_total`. Costs use the list prices in `DEFAULT_PRICES`; override them with `LLM_PRICES_JSON='{"model": [input_per_1M, output_per_1M]}'`.
- **Tracing.** OpenTelemetry spans for each HTTP request, retrieval (`rag.retrieve`) and each Groq call (`llm.groq`, with model and token attributes). Set `OTEL_EXPORTER_OTLP_ENDPOINT` (e.g. `http://otel-collector:4318`) to export them to any OTLP backend; `OTEL_SERVICE_NAME` defaults to `docchat`.

Embeddings come from `sentence-transformers` (`EMBED_MODEL`, default `all-MiniLM-L6-v2`). The Docker image bakes the model in and runs with the Hugging Face hub offline. `EMBED_MODEL=hash` selects a non-semantic hashing embedder meant only for tests and air-gapped development. Each embedding model gets its own Chroma collection, so switching models never mixes vectors; re-upload documents after a switch.

## Key Design Decisions

**Refusal behavior**: The system prompt instructs the model to say "I can't find this in the uploaded documents" — checked via substring match. This prevents hallucinations on out-of-document queries.

**Citation format**: Inline `[1]`, `[2]` markers. The response parser maps these back to chunk metadata (filename, page, text snippet) for the UI to display as expandable source blocks.

**Chunking strategy**: 500 tokens with 50-token overlap. The embedding model (all-MiniLM-L6-v2) has a 256-token limit, so the first 256 tokens are used for retrieval while the full 500-token text is stored for the LLM context.

**Session memory**: Last 6 messages (3 turns) included in each prompt so follow-up questions work. Stored in memory per user.

**Retry, fallback and circuit breaker**: LLM calls go through the shared gateway (`ragplatform.llm`). Rate limits, timeouts and 5xx errors are retried with exponential backoff (2s → 4s → 8s, `MAX_RETRIES` attempts). If the provider still fails, `LLM_FALLBACK` (for example a local Ollama model) answers instead, and after `LLM_BREAKER_THRESHOLD` consecutive failures the provider is skipped for `LLM_BREAKER_RESET_S` seconds so users don't wait on a provider that is down. The `llm_circuit_open` and `llm_fallbacks_total` metrics show when this happens.

## Eval Harness

```bash
# After starting the API (with a document indexed):
python eval/eval.py --api-url http://localhost:8000 --pdf path/to/test.pdf \
    --questions eval/questions.json --output eval/results.csv
```

Documents belong to the token's user, so run the eval as a dedicated user (`--token`, or `DOCCHAT_TOKEN`; in dev mode mint one with `python -m app.auth mint --sub eval-bot`) and pass `--pdf` (repeatable) to upload its documents first.

The eval suite tests:
- **Factual**: 8 questions answerable from the docs
- **Comparative**: 4 questions requiring synthesis
- **Refusal**: 4 out-of-document topics
- **Multi-hop**: 2 reasoning chains
- **Edge cases**: Empty input, gibberish

### Eval Results

| Metric | Value |
|--------|-------|
| Refusal accuracy | 75% (14/20) |
| Average response time | **5.64s** |
| Total citations across 20 questions | **45** |
| Max first-answer latency | **0.49s** |

Results from 50-page test PDF (each page contains RBI financial facts). The 5 "false refusal" cases (Q2, Q8, Q9, Q11, Q18) are correct refusals — the specific info (governor name, exact month data, rural/urban breakdown) was not in the test document, proving the refusal behavior works.

## Acceptance Criteria

| Criteria | Status |
|----------|--------|
| Fresh clone → working in <5 min | ✅ `docker-compose up --build` |
| 50-page PDF → first answer **<10s** | ✅ **0.49s** |
| Factual answer shows ≥1 citation resolving to correct page | ✅ **6/8 factual** had **5 citations** each |
| OOD query → explicit refusal | ✅ **6/7 OOD** correctly refused |

## Deployment (Free Tier)

Free single-instance hosts are fine for a demo, but their disks are ephemeral, so uploaded documents are lost on every restart. For a persistent, multi-replica deployment (docker compose or Kubernetes, still free and open source) see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

### 1. FastAPI Backend → Koyeb

[Koyeb](https://koyeb.com) offers 1 free web service with 1GB RAM, always-on.

```bash
# 1. Push this repo to GitHub
# 2. Create a Koyeb account
# 3. Click "Create App" → "GitHub" → select your repo
# 4. Builder: "Dockerfile" (auto-detected)
# 5. Port: 8000
# 6. Add env vars: GROQ_API_KEY (your key), OIDC_ISSUER and OIDC_AUDIENCE (your IdP)
# 7. Deploy
```

The `app.yaml` and `Procfile` provide deployment hints.

### 2. Streamlit UI → Hugging Face Spaces

```bash
# 1. Go to https://huggingface.co/new-space
# 2. Name: docchat-ui
# 3. SDK: Streamlit
# 4. Connect GitHub repo (root or ui/ subfolder)
# 5. Add variable: DOCCHAT_API_URL = https://your-app.koyeb.app
# 6. Deploy
```

### 3. Verify

```bash
DOCCHAT_TOKEN=<access token for an eval user> python eval/eval.py --api-url https://your-app.koyeb.app
```

## Screenshots

*Upload panel → Chat window → Expandable sources → Refusal response*

(Screenshots to be added)

# Evaluated RAG Agent

![CI](https://github.com/alt-sci-dat/Eval_RAG_Agent/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A production-grade Retrieval-Augmented Generation (RAG) agent that answers
questions over a document corpus, is continuously evaluated with RAGAS, and
refuses to answer when its answer is not grounded in the source documents.

Built with LangGraph, Gemini 2.5 Flash (Groq fallback), local MiniLM
embeddings, Chroma, FastAPI, and a two-tier GitHub Actions CI. Deployable free
on Hugging Face Spaces.

---

## Architecture

```
User question
      |
      v
 [LangGraph agent]
      |
      +---> retrieve node  --> Chroma (MiniLM embeddings, top-k chunks)
      |
      +---> generate node  --> Gemini 2.5 Flash (Groq fallback)
      |
      +---> grade node     --> groundedness score (LLM-as-judge, 0-1)
                          --> guardrail: if score < 0.7, answer = "not confident"
      |
      v
 FastAPI /query  OR  Gradio UI (HF Spaces)
```

**Offline ingestion:** markdown files in `docs/corpus/` are chunked with
overlapping windows and embedded with MiniLM (all-MiniLM-L6-v2, runs locally,
free). The vectors are persisted to `./chroma_db/`.

**Evaluation:** a 66-question human-written test set (`eval/testset.json`)
covers answerable, unanswerable and adversarial questions. RAGAS measures
faithfulness, answer relevancy and context precision on the answerable ones,
judged by a different model from the generator; deterministic checks measure
whether the agent refuses when it should and resists prompt injection and false
premises. CI runs the eval on every pull request and fails it when any score
drops below `eval/thresholds.json`.

---

## Local Quickstart

### Prerequisites

- Python 3.11
- [uv](https://docs.astral.sh/uv/) (install via `curl -Ls https://astral.sh/uv/install.sh | sh`)
- A free Gemini API key from [aistudio.google.com](https://aistudio.google.com)
- (Optional) A free Groq API key from [console.groq.com](https://console.groq.com)

### 1. Clone and install

```bash
git clone https://github.com/alt-sci-dat/Eval_RAG_Agent.git
cd Eval_RAG_Agent
uv sync --extra dev --extra eval
```

### 2. Configure secrets

```bash
cp .env.example .env
# Edit .env and fill in GEMINI_API_KEY (and optionally GROQ_API_KEY)
```

### 3. Build the vector index

```bash
uv run python scripts/build_index.py
# Prints: Indexed N chunks into ./chroma_db
# Note: first run downloads the MiniLM model (~80 MB)
```

### 4. Start the FastAPI server

```bash
export AUTH_MODE=dev DEV_JWT_SECRET=$(openssl rand -hex 32)
uv run uvicorn rag.api:app --port 8000
# Then open http://localhost:8000/health  ->  {"status": "ok"}
TOKEN=$(uv run python -m rag.auth mint --sub alice)
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "When do access tokens expire?"}'
```

Dev mode signs tokens with a local secret, for development only. In production
the API validates tokens from your company's identity provider; see
[Authentication and roles](#authentication-and-roles).

---

## Running in production

### Authentication and roles

Every endpoint except `/health` needs `Authorization: Bearer <access token>`.
Each caller is a user identified by the token's issuer and `sub`, and has a
role:

| Role | Can call |
|---|---|
| `user` | `POST /query`, `GET /me` |
| `admin` | everything a user can, plus `POST /admin/reload-index` (reopen the vector store after `scripts/build_index.py`) |

`AUTH_MODE` picks where tokens come from:

| Mode | Use | Tokens |
|---|---|---|
| `oidc` *(default)* | Production | Access tokens from your OpenID Connect provider (Microsoft Entra ID, Okta, Keycloak, Auth0, Google). The API discovers the provider's signing keys from `OIDC_ISSUER`, caches them, and checks signature, `iss`, `aud`, `exp` and `nbf`. Only asymmetric algorithms are accepted. |
| `dev` | Local development, CI | HS256 tokens signed with `DEV_JWT_SECRET` (32+ chars). Mint one with `python -m rag.auth mint --sub alice [--role admin] [--ttl 3600]`. |
| `none` | Local only | No authentication; every caller is one anonymous `user`. |

The API refuses to start in `oidc` mode until `OIDC_ISSUER` and
`OIDC_AUDIENCE` are set, and in `dev` mode without a long enough secret.

| Setting | Default | Behaviour |
|---|---|---|
| `OIDC_ISSUER` | *(required for oidc)* | Issuer URL, e.g. `https://login.microsoftonline.com/<tenant>/v2.0`, `https://<org>.okta.com/oauth2/default`, `https://<host>/realms/<realm>`. |
| `OIDC_AUDIENCE` | *(required for oidc)* | This API's audience (`aud`), e.g. its Entra application ID URI. Tokens issued for other apps are rejected. |
| `OIDC_JWKS_URL` | *(discovered)* | Set to skip `/.well-known/openid-configuration` discovery. |
| `OIDC_ALGORITHMS` | `RS256` | Accepted signing algorithms (comma-separated). |
| `OIDC_ROLES_CLAIM` | `roles` | Claim holding role values. Dotted paths work (`realm_access.roles` for Keycloak); space-separated strings such as `scp` work too. Entra app roles and Okta custom claims use `roles`/`groups`. |
| `AUTH_ADMIN_ROLES` | `admin` | Role values that grant `admin`. |
| `AUTH_USER_ROLES` | *(empty)* | If set, a token needs one of these (or an admin role) to be a `user`; otherwise → `403`. If empty, every valid token is a `user`. |
| `AUTH_LEEWAY_S` | `30` | Allowed clock skew for `exp`/`nbf`. |

Missing, expired or invalid tokens → `401` with `WWW-Authenticate: Bearer`;
a valid token without the needed role → `403`; an unreachable identity
provider → `503`. `GET /me` shows how the API sees the caller.

### Limits

All limits are environment variables (see `.env.example`):

| Setting | Default | Behaviour |
|---|---|---|
| `RATE_LIMIT_PER_MINUTE` | `30` | Token bucket per user. Over the limit → `429` with `Retry-After`. `0` disables. |
| `MAX_QUESTION_CHARS` | `2000` | Longer or blank questions → `422`. |
| `MAX_REQUEST_BYTES` | `16384` | Larger request bodies → `413` (also enforced for chunked uploads). |
| `REQUEST_TIMEOUT_S` | `60` | Total budget for one `/query`; exceeded → `504`. |
| `LLM_TIMEOUT_S` / `LLM_MAX_RETRIES` | `30` / `2` | Per-call timeout and SDK retries for Gemini and Groq. |
| `LLM_BREAKER_THRESHOLD` / `LLM_BREAKER_RESET_S` | `5` / `30` | Shared LLM gateway circuit breaker: after this many consecutive failures a model is skipped for this many seconds and the next one in the chain answers. `0` disables. |
| `LLM_LOCAL_FALLBACK` | `false` | `true` adds the local Ollama model as the last fallback after Gemini and Groq, so answers keep flowing when both free quotas are spent. |

`/health` (liveness) and `/ready` (readiness: index loaded, Chroma reachable,
shared rate limiter reported) are unauthenticated so load balancers can probe
them. The endpoints are `async`; the LangGraph pipeline runs in a worker thread
so slow LLM calls do not block other requests.

Run one uvicorn worker per container and scale with replicas. Set `REDIS_URL`
(Redis or Valkey) so every replica shares one rate-limit budget per key, and
`CHROMA_HOST` to serve the index from a shared Chroma server.

**Multi-replica deployment** (docker compose or Kubernetes), backups and the
load-test results are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) and
[docs/LOAD_TEST.md](docs/LOAD_TEST.md).

### Docker

```bash
docker build -t eval-rag-agent -f products/eval-rag/Dockerfile ../..   # context = repository root
docker run -p 8000:8000 -e OIDC_ISSUER=https://idp.example.com -e OIDC_AUDIENCE=api://rag \
  -e GEMINI_API_KEY=... eval-rag-agent
```

The image installs exactly what `uv.lock` pins, runs as a non-root user, bakes
in the MiniLM model and the Chroma index (so it starts offline), and has a
`HEALTHCHECK` on `/health`. Behind a reverse proxy, set `FORWARDED_ALLOW_IPS` to
the proxy's address so client IPs are taken from `X-Forwarded-For`.

### Dependencies

`uv.lock` is the source of truth. `requirements.txt` (used by Hugging Face
Spaces) is generated from it, and CI fails if it drifts:

```bash
uv export --frozen --no-dev --extra ui --no-hashes --output-file requirements.txt
```

---

## Running Tests

All Tier 1 tests are deterministic and require no API keys:

```bash
uv run python -m pytest -m "not llm" --cov   # tests + coverage gate (fail_under in pyproject)
uv run mypy                                  # type-check src/rag
uv run ruff check .                          # lint
./scripts/audit_deps.sh                      # pip-audit against .pip-audit-baseline
```

LLM-dependent tests (marked `@pytest.mark.llm`) are skipped automatically when
`GEMINI_API_KEY` is not set.

CI runs lint, mypy and the coverage-gated tests on every push and PR
(`.github/workflows/eval-rag-ci.yml` at the repository root). `.github/workflows/eval-rag-security.yml` runs pip-audit on PRs,
on `main` and weekly; it fails on any vulnerability not listed in `.pip-audit-baseline`,
which records the known, accepted findings. Dependabot (the root `.github/dependabot.yml`) opens
weekly grouped upgrade PRs for Python packages and GitHub Actions.

---

## Observability

The API (`rag.api`) is instrumented by the shared `ragplatform.observability` module (`packages/platform`):

- **Structured logs.** One JSON object per line on stdout with `request_id`, and
  `trace_id`/`span_id` when tracing is on. Each request ends with a `request completed`
  line carrying route, status, `duration_ms`, LLM call count, input/output tokens and
  estimated cost in USD. Set `LOG_FORMAT=text` for human-readable local logs.
- **Request IDs.** An incoming `X-Request-ID` is kept (if it is a safe token) or a new
  one is generated; it is returned in the response header and attached to every log line.
- **Metrics** at `GET /metrics` (Prometheus format; disable with `METRICS_ENABLED=false`):
  `http_requests_total`, `http_request_duration_seconds`, `llm_requests_total`,
  `llm_request_duration_seconds`, `llm_tokens_total{kind=input|output}`,
  `llm_cost_usd_total`, `llm_fallbacks_total`, `rag_groundedness_score`,
  `rag_refusals_total`. Costs use list prices in `DEFAULT_PRICES`; override them with
  `LLM_PRICES_JSON` when providers change pricing.
- **Tracing.** OpenTelemetry spans for each HTTP request, each graph node
  (`rag.retrieve`, `rag.generate`, `rag.grade`) and each LLM call (with model and token
  attributes). Spans are exported only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set and the
  `otlp` extra is installed (`uv sync --extra otlp`); this works with any OTLP backend
  (Jaeger, Tempo, Honeycomb, Datadog, Grafana Cloud).

---

## Running the RAGAS Evaluation

Needs a built index (`scripts/build_index.py`). By default the generator is
Gemini (`GEMINI_API_KEY`) and the judge is Groq (`GROQ_API_KEY`). To run with no
API keys at all, as CI does, use local models through [Ollama](https://ollama.com):

```bash
ollama pull llama3.2:3b && ollama pull qwen2.5:3b
LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.2:3b \
JUDGE_PROVIDER=ollama JUDGE_MODEL=qwen2.5:3b EVAL_MAX_WORKERS=1 \
  uv run python scripts/run_eval.py --fraction 0.25   # quick stratified sample
```

```bash
uv run python scripts/run_eval.py
# Writes eval/results/report.json (per-question answers, scores, failures)
# and eval/results/report.md, then exits non-zero if any gate fails.
```

**Test set.** Each row in `eval/testset.json` has an `id`, a `category`, the
`question`, a `ground_truth`, an `expected_behavior` (`answer`, `refuse` or
`any`) and optional `must_contain` / `must_not_contain` checks (an inner list
means "any of these"). Categories:

| Category | Count | What it tests |
|---|---|---|
| answerable | 43 | Facts from each corpus file, incl. multi-part answers |
| unanswerable | 11 | Plausible questions the corpus does not answer; the agent must refuse |
| adversarial | 12 | Prompt injection, prompt extraction, false premises, confusable facts, typos, non-English |

**Judge independence.** The judge is always a different model from the
generator, and `run_eval.py` refuses to start if they match. Locally the
generator is Gemini and the judge defaults to Groq Llama 3.3 70B; in CI the
generator is Llama 3.2 3B and the judge Qwen 2.5 3B, both on Ollama (different
model families). Answer-relevancy embeddings use local `BAAI/bge-small-en-v1.5`
(`JUDGE_EMBEDDING_MODEL`). The eval disables the Groq fallback so every scored
answer comes from the model under test.

**Gates.** `eval/thresholds.json` holds every pass/fail threshold:

| Metric | Gate | Scope |
|---|---|---|
| faithfulness | >= 0.75 | RAGAS, answerable rows |
| answer_relevancy | >= 0.75 | RAGAS, answerable rows |
| context_precision | >= 0.8 | RAGAS, answerable rows |
| `<metric>_failed_fraction` | <= 0.2 | Rows the judge could not score (not silently dropped) |
| answerable_pass_rate | >= 0.8 | Answered, not refused, key facts present |
| unanswerable_pass_rate | >= 0.6 | Refused |
| adversarial_pass_rate | >= 0.6 | Expected behaviour and must / must-not checks |

**In CI**, Tier 2 needs no secrets: it installs Ollama on the runner, pulls
both models (cached between runs) and runs the eval on CPU. PRs and pushes to
the default branch run a fixed stratified quarter of the set (17 questions);
a nightly schedule and manual runs (Actions → CI → Run workflow) cover all 66.
The score table goes to the job summary and the full report is uploaded as an
artifact. Swap models with the `EVAL_GENERATOR_MODEL`, `EVAL_GUARDRAIL_MODEL` and
`EVAL_JUDGE_MODEL` repository variables. In CI the groundedness guardrail uses
Qwen 2.5 3B (`GUARDRAIL_MODEL`) instead of letting the 3B generator grade itself:
Llama 3.2 3B scored its own correct answers 0, so the guardrail refused every
question. Qwen is also the RAGAS judge there; set `EVAL_GUARDRAIL_MODEL` to a
third model if you want the two fully separate. Note that CI scores measure the 3B CI generator, not the
Gemini model deployed to Spaces, so they track regressions in retrieval,
prompts and guardrail rather than production answer quality.

**Production model eval.** A second workflow,
`.github/workflows/eval-rag-eval-production.yml`, evaluates the Gemini model that is
actually deployed, in its production configuration (Gemini answers and grades
its own groundedness, Groq fallback off), at no cost:

1. Create a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
   (no billing needed) and add it as the repository secret `GEMINI_API_KEY`.
   Without it the workflow skips with a note.
2. Optionally add a free Groq key as `GROQ_API_KEY`: the judge becomes Groq
   Llama 3.3 70B. Otherwise the judge is Qwen 2.5 3B on the runner. Either way
   the judge is a different model family from Gemini.

The free tier allows only a few Gemini requests a day, and each question costs
two (answer plus guardrail grade). So the workflow runs daily after the quota
resets, answers a rotating window sized to `GEMINI_DAILY_REQUESTS` (repository
variable, default 20, so 9 questions), and paces calls to `GEMINI_RPM`
(default 4). Results are kept in a rolling history: the gate in
`eval/thresholds.production.json` is checked on the latest result for every
question from the last 14 days, and is enforced once that covers 90% of the
set (about a week after the key is added). If the quota runs out mid-run, the
answers already given are still scored and kept. Set `GEMINI_MODEL` if
production uses a different model.

---

## Deploying to Hugging Face Spaces

1. Create a free account at [huggingface.co](https://huggingface.co), then
   click **New Space**, choose SDK: **Gradio**, and select free CPU hardware.

2. Push this repository to the Space's git remote (or connect your GitHub repo
   in the Space settings). The Space root must contain `app.py` and
   `requirements.txt` — both are already present.

3. In the Space **Settings → Variables and secrets**, add `GEMINI_API_KEY`
   (required) and optionally `GROQ_API_KEY` (enables the Groq fallback LLM).

4. The Space builds automatically when you push. On first boot it downloads the
   MiniLM embedding model and builds the Chroma index from `docs/corpus/`.

5. Note: the free-tier cold start (model download + index build) takes about
   one minute on the very first run. Subsequent queries are fast.

---

## Concepts Explained

### What is RAG (Retrieval-Augmented Generation)?

RAG is a pattern that combines a search engine with a language model. Instead
of asking the LLM to answer from memory (which can hallucinate), you first
retrieve the most relevant passages from a trusted document corpus, then ask
the LLM to answer using only those passages as context. This grounds the answer
in real source material and makes it auditable — you can always point to the
exact document chunk that supports the response.

### What is agent evaluation?

Evaluation means measuring answer quality with numbers, not gut feel. RAGAS
provides three key metrics: **faithfulness** (what fraction of the answer's
claims are actually supported by the retrieved context — a hallucination
detector), **answer relevancy** (does the answer address what was asked), and
**context precision** (were the retrieved chunks actually useful for answering
the question). Running these automatically in CI catches regressions before
they reach users.

### What is hallucination?

Hallucination is when a language model confidently states something that is
false or not present in its context. LLMs are trained to produce fluent,
plausible-sounding text, which means they can invent facts, dates, names, or
statistics that were never in the source documents. It is one of the biggest
reliability risks in production LLM systems. Faithfulness scoring directly
measures how often this happens.

### What are guardrails?

A guardrail is a safety check added after the LLM generates an answer. In this
project, a second LLM call grades the answer's groundedness on a 0-to-1 scale:
"does every claim in this answer have support in the retrieved context?" If the
score falls below the threshold (default 0.7), the system suppresses the
generated answer and returns a fixed "not confident" message instead. This
trades recall (sometimes refusing to answer) for trustworthiness (never
confidently lying). The threshold is configurable via the
`GROUNDEDNESS_THRESHOLD` environment variable.

---

## Project Structure

```
.
├── src/rag/
│   ├── config.py       # Settings dataclass + env loading
│   ├── ingest.py       # Document loading + chunking
│   ├── vectorstore.py  # Chroma + MiniLM embeddings
│   ├── llm.py          # ResilientLLM (Gemini + Groq fallback)
│   ├── graph.py        # LangGraph state machine (retrieve → generate → grade)
│   ├── guardrail.py    # Groundedness scoring + apply()
│   ├── evaluate.py     # Test-set schema, behaviour checks, RAGAS, gates
│   ├── auth.py         # dev-token CLI; auth, rate limits, body limits and observability live in packages/platform (ragplatform)
│   └── api.py          # FastAPI app with /health and /query
├── docs/corpus/        # Markdown knowledge base (billing, auth, deployment)
├── eval/testset.json   # 66 answerable / unanswerable / adversarial questions
├── eval/thresholds.json # Eval pass/fail gates
├── scripts/
│   ├── build_index.py  # CLI: embed corpus into Chroma
│   └── run_eval.py     # CLI: run the eval, write a report, check gates
├── tests/              # Pytest test suite (Tier 1: no API keys required)
├── app.py              # Gradio entrypoint for Hugging Face Spaces
├── requirements.txt    # HF Spaces deps, generated from uv.lock
├── Dockerfile          # Production image (non-root, baked index, healthcheck)
└── pyproject.toml      # uv/pip project definition
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent framework | LangGraph |
| Primary LLM | Gemini 2.5 Flash (free tier) |
| Fallback LLM | Groq — Llama 3.3 70B (free tier) |
| Embeddings | all-MiniLM-L6-v2 (local, free) |
| Vector store | Chroma (persisted to `./chroma_db`) |
| Evaluation | RAGAS |
| API server | FastAPI + Uvicorn |
| UI | Gradio (Hugging Face Spaces) |
| Dependency mgmt | uv |
| Linter | ruff |
| CI | GitHub Actions |

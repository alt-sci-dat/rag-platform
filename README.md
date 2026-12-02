# RAG Platform

One repository for the enterprise RAG products and the platform they share.

| Path | What it is |
| --- | --- |
| `products/eval-rag/` | **Eval RAG Agent**: governed knowledge-base Q&A with a groundedness guardrail and an evaluation gate in CI. Formerly `alt-sci-dat/Eval_RAG_Agent`. |
| `products/doc-chat/` | **Doc-Chat**: private document workspace; upload files and chat with them, with citations and history. Formerly `alt-sci-dat/Doc-Chat`. |
| `packages/platform/` | `ragplatform`, the shared modules: `identity` (OIDC/JWT sign-in, roles), `http` (rate and body limits, early auth), `observability` (logs, request ids, metrics, traces), `db`, `tenancy` and `audit` (client organisations and the audit log, see [docs/TENANCY_AND_AUDIT.md](docs/TENANCY_AND_AUDIT.md)), `admin` (shared admin routes), `retrieval` (tenant-scoped vector store: Postgres + pgvector, or Chroma), `llm` (the LLM gateway: ordered provider chain with retries, fallback and circuit breakers; Groq, Ollama and vLLM over plain HTTP, Gemini through LangChain). Retrieval, ingestion, answer pipeline, evaluation and the admin console follow in later phases. |
| `.github/workflows/` | CI per product. Each workflow is prefixed with its product and runs only when that product, the shared platform, or the workflow itself changes. |

Both products were imported with their full git history (`git log -- products/doc-chat`), so blame and history still work.

## Working on a product

Each product keeps its own README, Dockerfile, deployment files and tests, and installs `packages/platform` as an editable dependency. Docker images build from the repository root so they can include the platform:

```bash
cd products/eval-rag && uv sync --extra dev && uv run pytest
cd products/doc-chat && pip install -r requirements-dev.txt && pytest
cd packages/platform && pip install -e '.[dev,redis]' && pytest

docker build -f products/eval-rag/Dockerfile .   # from the repository root
```

A change under `packages/` runs the platform's own CI and both products' CI.

## Architecture

The target design (module boundaries, multi-tenancy, sign-in, admin, audit, scaling on free and open-source infrastructure) and the phased build plan are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

# RAG Platform

One repository for the enterprise RAG products and the platform they share.

| Path | What it is |
| --- | --- |
| `products/eval-rag/` | **Eval RAG Agent**: governed knowledge-base Q&A with a groundedness guardrail and an evaluation gate in CI. Formerly `alt-sci-dat/Eval_RAG_Agent`. |
| `products/doc-chat/` | **Doc-Chat**: private document workspace; upload files and chat with them, with citations and history. Formerly `alt-sci-dat/Doc-Chat`. |
| `packages/platform/` | *(Phase 1)* Shared modules: config, observability, HTTP security, identity, then tenancy, audit, LLM gateway, retrieval, ingestion, answer pipeline, evaluation and admin. |
| `.github/workflows/` | CI per product. Each workflow is prefixed with its product and runs only when that product, the shared platform, or the workflow itself changes. |

Both products were imported with their full git history (`git log -- products/doc-chat`), so blame and history still work.

## Working on a product

Each product is still self-contained in its folder and keeps its own README, Dockerfile, deployment files and tests:

```bash
cd products/eval-rag && uv sync --extra dev && uv run pytest
cd products/doc-chat && pip install -r requirements-dev.txt && pytest
```

## Architecture

The target design (module boundaries, multi-tenancy, sign-in, admin, audit, scaling on free and open-source infrastructure) and the phased build plan are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

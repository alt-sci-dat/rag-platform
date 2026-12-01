# Design: Production-Grade Evaluated RAG Agent

**Status:** Approved 2026-06-17
**Owner:** Hemanth Palagani

## Goal

A production-grade Retrieval-Augmented Generation (RAG) agent that answers
questions over a document corpus, is continuously *evaluated* for quality, and
*refuses to answer* when it isn't confident — deployed free and runnable in CI.
This is a flagship resume project; code must be clean, modular, and tested, and
each concept (RAG, evaluation, hallucination, guardrails) is taught in plain
English as it is built.

## Locked decisions

| Concern | Decision | Why |
|---|---|---|
| Corpus | Self-contained markdown tech docs (generated) | Reproducible, no downloads, author knows ground truth |
| Embeddings | Local `all-MiniLM-L6-v2` (sentence-transformers) | Free, deterministic, no secret needed for retrieval |
| LLM | Gemini 2.5 Flash (free) primary, Groq (Llama 3.x) fallback | Free tiers; fallback for resilience |
| Agent framework | LangGraph | Explicit, inspectable state machine |
| Vector store | Chroma (local, `./chroma_db`) | Free, embeddable, simple |
| API | FastAPI | Standard, async, auto docs |
| Eval | RAGAS (faithfulness, answer relevance, context precision) | Standard RAG eval library |
| CI | GitHub Actions, two-tier | Fast tests always; gated LLM eval |
| Deploy | Hugging Face Spaces | Free hosting |
| Tooling | Python 3.11, `uv`, `pytest`, `ruff` | Modern, fast, reproducible |

## Architecture

```
INGESTION (offline, once):
  docs/*.md -> load -> chunk (overlap) -> embed (MiniLM) -> Chroma (./chroma_db)

QUERY TIME (LangGraph):
  question -> [retrieve] -> [generate w/ Gemini] -> [grade groundedness]
                                 groundedness < threshold -> "not confident" (guardrail)
                                 groundedness >= threshold -> answer + sources

API:
  POST /query  -> runs the graph
  GET  /health
```

## Components (each: one job, independently testable)

| Module | Responsibility | Depends on |
|---|---|---|
| `src/ingest.py` | Load `docs/*.md`, split into overlapping chunks | text splitter |
| `src/vectorstore.py` | Build/load Chroma; embed with MiniLM | sentence-transformers, Chroma |
| `src/agent/llm.py` | `invoke()` wrapper: Gemini primary, Groq fallback | google-genai, groq |
| `src/agent/guardrail.py` | Map groundedness score -> answer vs. "not confident" | — |
| `src/agent/graph.py` | LangGraph: retrieve -> generate -> grade -> guardrail | llm, vectorstore, guardrail |
| `src/eval/ragas_eval.py` | Run RAGAS metrics on the test set, enforce thresholds | RAGAS |
| `eval/testset.json` | Human-written Q + ground-truth-A pairs | — |
| `src/api/main.py` | FastAPI `/query`, `/health` | graph |
| `.github/workflows/ci.yml` | Tier 1 deterministic tests; Tier 2 gated RAGAS | — |

## Guardrail

After generation, an LLM grading call scores whether every claim in the answer
is supported by the retrieved chunks (0–1). If score < threshold (default 0.7,
env-configurable), return
`{"answer": "I'm not confident enough to answer this from the documents.",
"confident": false}`. The system prefers "I don't know" over hallucination.

## Testing

- **Tier 1 (every push, no API):** chunking produces expected chunks; Chroma
  returns nearest neighbours for a known query; guardrail returns "not
  confident" below threshold and passes above it; API schemas validate.
  Deterministic, fast, no secrets.
- **Tier 2 (gated job, needs `GEMINI_API_KEY` secret):** RAGAS scores the test
  set; build fails if faithfulness / context precision drop below thresholds.

## Build order (one subagent task each; review between)

1. Scaffold: `uv`, deps, layout, `.env.example`, README skeleton
2. Docs corpus + ingestion + chunking  *(teach chunking)*
3. Chroma + local embeddings  *(teach embeddings/vectors)*
4. LangGraph agent loop + Gemini/Groq fallback  *(teach agents)*
5. RAGAS eval + test set  *(teach evaluation metrics)*
6. Groundedness guardrail  *(teach hallucination & guardrails)*
7. FastAPI service
8. GitHub Actions two-tier CI
9. Hugging Face Spaces deployment guide

## Out of scope (YAGNI)

Multi-user auth, persistent server-side vector DB hosting, streaming responses,
re-ranking models, multi-modal input, conversation memory. Can be added later.

# Evaluated RAG Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-grade, continuously-evaluated RAG agent that answers questions over a markdown corpus, refuses to answer when not grounded, serves over FastAPI, and is gated by a RAGAS eval in CI.

**Architecture:** Offline ingestion embeds chunked markdown into a local Chroma store using a local MiniLM model. At query time a LangGraph state machine retrieves chunks, generates an answer with Gemini 2.5 Flash (Groq fallback), grades groundedness, and applies a guardrail that returns "not confident" below a threshold. RAGAS scores quality against a human-written test set; CI runs deterministic tests on every push and a gated RAGAS job when a secret key is present.

**Tech Stack:** Python 3.11, uv, LangGraph, langchain-google-genai (Gemini 2.5 Flash), langchain-groq (Llama 3.3 fallback), langchain-huggingface (all-MiniLM-L6-v2), Chroma, RAGAS, FastAPI, pytest, ruff, GitHub Actions, Hugging Face Spaces.

## Global Constraints

- Python 3.11; dependency/venv management via `uv`.
- All free tiers only: local embeddings (no embedding API), Gemini 2.5 Flash free tier, Groq free tier.
- Secrets read from env only (`GEMINI_API_KEY`, `GROQ_API_KEY`); never committed. `.env` is gitignored.
- Gemini model id: `gemini-2.5-flash`. Groq model id: `llama-3.3-70b-versatile`. Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.
- Chroma persists to `./chroma_db`. Default groundedness threshold `0.7`, overridable via `GROUNDEDNESS_THRESHOLD` env.
- Tier 1 tests must run with **no network/API calls** and no secrets. LLM-dependent tests are marked `@pytest.mark.llm` and skipped when `GEMINI_API_KEY` is unset.
- Lint clean under `ruff`. Frequent commits using Conventional Commit messages.
- Each module has one responsibility; keep files focused and small.

---

### Task 1: Project scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `README.md`
- Create: `src/rag/__init__.py`
- Create: `src/rag/config.py`
- Create: `tests/__init__.py`
- Create: `tests/test_config.py`
- Create: `conftest.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `rag.config.Settings` dataclass with fields `gemini_model: str`, `groq_model: str`, `embedding_model: str`, `chroma_dir: str`, `collection_name: str`, `groundedness_threshold: float`, `chunk_size: int`, `chunk_overlap: int`, `top_k: int`, `gemini_api_key: str | None`, `groq_api_key: str | None`; and `get_settings() -> Settings` reading env with the defaults from Global Constraints.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "eval-rag-agent"
version = "0.1.0"
description = "Production-grade evaluated RAG agent"
requires-python = ">=3.11,<3.13"
dependencies = [
    "langgraph>=0.2.0",
    "langchain-core>=0.3.0",
    "langchain-google-genai>=2.0.0",
    "langchain-groq>=0.2.0",
    "langchain-huggingface>=0.1.0",
    "langchain-chroma>=0.1.4",
    "chromadb>=0.5.0",
    "sentence-transformers>=3.0.0",
    "fastapi>=0.115.0",
    "uvicorn>=0.30.0",
    "python-dotenv>=1.0.0",
    "pydantic>=2.7.0",
]

[project.optional-dependencies]
eval = ["ragas>=0.2.0", "datasets>=2.20.0"]
dev = ["pytest>=8.0.0", "ruff>=0.6.0", "httpx>=0.27.0"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.pytest.ini_options]
markers = ["llm: tests that call a real LLM (skipped without GEMINI_API_KEY)"]
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 2: Create `.env.example`**

```bash
# Copy to .env and fill in. Free keys: https://aistudio.google.com (Gemini), https://console.groq.com (Groq)
GEMINI_API_KEY=
GROQ_API_KEY=
GROUNDEDNESS_THRESHOLD=0.7
```

- [ ] **Step 3: Create `src/rag/__init__.py`** (empty file) and `tests/__init__.py` (empty file).

- [ ] **Step 4: Write the failing test** in `tests/test_config.py`

```python
from rag.config import get_settings


def test_defaults_present(monkeypatch):
    monkeypatch.delenv("GROUNDEDNESS_THRESHOLD", raising=False)
    s = get_settings()
    assert s.gemini_model == "gemini-2.5-flash"
    assert s.groq_model == "llama-3.3-70b-versatile"
    assert s.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert s.groundedness_threshold == 0.7
    assert s.top_k == 4


def test_threshold_override(monkeypatch):
    monkeypatch.setenv("GROUNDEDNESS_THRESHOLD", "0.9")
    assert get_settings().groundedness_threshold == 0.9
```

- [ ] **Step 5: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL (ModuleNotFoundError: rag.config).

- [ ] **Step 6: Implement `src/rag/config.py`**

```python
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    gemini_model: str
    groq_model: str
    embedding_model: str
    chroma_dir: str
    collection_name: str
    groundedness_threshold: float
    chunk_size: int
    chunk_overlap: int
    top_k: int
    gemini_api_key: str | None
    groq_api_key: str | None


def get_settings() -> Settings:
    return Settings(
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        chroma_dir=os.getenv("CHROMA_DIR", "./chroma_db"),
        collection_name=os.getenv("COLLECTION_NAME", "docs"),
        groundedness_threshold=float(os.getenv("GROUNDEDNESS_THRESHOLD", "0.7")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
        top_k=int(os.getenv("TOP_K", "4")),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )
```

- [ ] **Step 7: Create `conftest.py`** at repo root (ensures `src` import path even outside uv)

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `uv run pytest tests/test_config.py -v`
Expected: PASS (2 passed).

- [ ] **Step 9: Create `README.md`** with project title, one-paragraph description, and a "Quickstart" placeholder section listing `uv sync`, `uv run pytest`. (Filled out fully in Task 9.)

- [ ] **Step 10: Commit**

```bash
git add -A
git commit -m "chore: scaffold project with config and tooling"
```

---

### Task 2: Corpus + ingestion + chunking

**Concept to teach in review:** *Chunking* — LLMs and retrievers work on small passages, not whole files. We split documents into overlapping windows so a relevant fact isn't cut in half at a boundary; overlap preserves context across the cut.

**Files:**
- Create: `docs/corpus/billing.md`, `docs/corpus/auth.md`, `docs/corpus/deployment.md` (realistic fictional product docs, ~300–500 words each, with clear factual statements)
- Create: `src/rag/ingest.py`
- Test: `tests/test_ingest.py`

**Interfaces:**
- Consumes: `rag.config.get_settings`.
- Produces: `load_documents(corpus_dir: str) -> list[Document]` (langchain `Document` with `page_content` and `metadata={"source": <filename>}`); `chunk_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]`.

- [ ] **Step 1: Create the three corpus markdown files.** Each must contain unambiguous facts a test can assert on. Example required sentence in `billing.md`: "The Free tier includes 1,000 API calls per month." In `auth.md`: "Access tokens expire after 60 minutes." In `deployment.md`: "Deployments to the Production environment require two approvals."

- [ ] **Step 2: Write the failing test** in `tests/test_ingest.py`

```python
from rag.ingest import load_documents, chunk_documents


def test_load_documents_reads_corpus():
    docs = load_documents("docs/corpus")
    assert len(docs) >= 3
    assert all(d.metadata.get("source") for d in docs)
    assert any("1,000 API calls" in d.page_content for d in docs)


def test_chunking_splits_and_overlaps():
    docs = load_documents("docs/corpus")
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > len(docs)
    assert all(len(c.page_content) <= 400 for c in chunks)
    assert all(c.metadata.get("source") for c in chunks)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_ingest.py -v`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 4: Implement `src/rag/ingest.py`**

```python
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(corpus_dir: str) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def chunk_documents(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)
```

Note: `langchain_text_splitters` ships with `langchain-core`'s ecosystem; if import fails add `langchain-text-splitters>=0.3.0` to `pyproject.toml` dependencies and re-run `uv sync`.

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_ingest.py -v`
Expected: PASS (2 passed).

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: add corpus and document ingestion with chunking"
```

---

### Task 3: Chroma vector store + local embeddings

**Concept to teach in review:** *Embeddings & vectors* — text turned into number-lists capturing meaning; similar meaning => nearby vectors. Retrieval = find the chunk vectors nearest the question vector. MiniLM runs locally, so this is free and deterministic.

**Files:**
- Create: `src/rag/vectorstore.py`
- Create: `scripts/build_index.py`
- Test: `tests/test_vectorstore.py`

**Interfaces:**
- Consumes: `rag.ingest`, `rag.config`.
- Produces: `get_embeddings(model_name: str)` -> langchain Embeddings; `build_vectorstore(chunks, embeddings, persist_dir, collection_name) -> Chroma`; `load_vectorstore(embeddings, persist_dir, collection_name) -> Chroma`; `retrieve(vs, query: str, k: int) -> list[Document]`.

- [ ] **Step 1: Write the failing test** in `tests/test_vectorstore.py`

```python
import tempfile

from rag.ingest import load_documents, chunk_documents
from rag.vectorstore import get_embeddings, build_vectorstore, retrieve


def test_retrieval_finds_relevant_chunk():
    docs = load_documents("docs/corpus")
    chunks = chunk_documents(docs, chunk_size=400, chunk_overlap=80)
    emb = get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    with tempfile.TemporaryDirectory() as d:
        vs = build_vectorstore(chunks, emb, persist_dir=d, collection_name="t")
        hits = retrieve(vs, "How long until an access token expires?", k=3)
    assert len(hits) == 3
    assert any("60 minutes" in h.page_content for h in hits)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_vectorstore.py -v`
Expected: FAIL (ModuleNotFoundError). First run downloads the MiniLM model (~80MB) — allow time.

- [ ] **Step 3: Implement `src/rag/vectorstore.py`**

```python
from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


def get_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(
    chunks: list[Document], embeddings, persist_dir: str, collection_name: str
) -> Chroma:
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )


def load_vectorstore(embeddings, persist_dir: str, collection_name: str) -> Chroma:
    return Chroma(
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )


def retrieve(vs: Chroma, query: str, k: int) -> list[Document]:
    return vs.similarity_search(query, k=k)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_vectorstore.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Implement `scripts/build_index.py`** (CLI to build the persistent index)

```python
"""Build the persistent Chroma index from docs/corpus."""
from rag.config import get_settings
from rag.ingest import load_documents, chunk_documents
from rag.vectorstore import get_embeddings, build_vectorstore


def main() -> None:
    s = get_settings()
    docs = load_documents("docs/corpus")
    chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
    emb = get_embeddings(s.embedding_model)
    build_vectorstore(chunks, emb, s.chroma_dir, s.collection_name)
    print(f"Indexed {len(chunks)} chunks into {s.chroma_dir}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Build the index and verify**

Run: `uv run python scripts/build_index.py`
Expected: prints "Indexed N chunks into ./chroma_db".

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "feat: add Chroma vector store with local MiniLM embeddings"
```

---

### Task 4: LangGraph agent loop + Gemini/Groq fallback

**Concept to teach in review:** *Agent* — instead of one prompt, a small state machine with named steps (nodes) and a shared state passed between them. Here: retrieve -> generate. The LLM wrapper tries Gemini first and falls back to Groq on error, so a rate-limit doesn't take the system down.

**Files:**
- Create: `src/rag/llm.py`
- Create: `src/rag/graph.py`
- Test: `tests/test_llm.py`, `tests/test_graph.py`

**Interfaces:**
- Consumes: `rag.config`, `rag.vectorstore`.
- Produces:
  - `llm.get_llm(settings) -> ResilientLLM` with method `invoke(prompt: str) -> str` (tries Gemini, falls back to Groq).
  - `graph.AgentState` TypedDict: `{"question": str, "documents": list[Document], "answer": str, "groundedness": float, "confident": bool}`.
  - `graph.build_graph(vs, llm, settings)` -> compiled LangGraph app with `.invoke({"question": q})` returning the final state. (Groundedness/guardrail nodes are stubbed here returning `groundedness=1.0, confident=True`; Task 6 replaces the stub.)

- [ ] **Step 1: Write the failing test** for the LLM fallback in `tests/test_llm.py` (no network — uses fakes)

```python
from rag.llm import ResilientLLM


class _Fail:
    def invoke(self, _):
        raise RuntimeError("rate limited")


class _Ok:
    def __init__(self, text):
        self._text = text

    def invoke(self, _):
        class M:  # mimic langchain message
            content = self._text
        return M()


def test_falls_back_to_secondary():
    llm = ResilientLLM(primary=_Fail(), secondary=_Ok("hi from groq"))
    assert llm.invoke("q") == "hi from groq"


def test_uses_primary_when_ok():
    llm = ResilientLLM(primary=_Ok("hi from gemini"), secondary=_Fail())
    assert llm.invoke("q") == "hi from gemini"
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_llm.py -v`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `src/rag/llm.py`**

```python
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class ResilientLLM:
    """Calls the primary LLM, falling back to the secondary on any error."""

    def __init__(self, primary, secondary=None):
        self._primary = primary
        self._secondary = secondary

    def invoke(self, prompt: str) -> str:
        try:
            return self._primary.invoke(prompt).content
        except Exception as exc:  # noqa: BLE001 - resilience wrapper
            if self._secondary is None:
                raise
            logger.warning("Primary LLM failed (%s); falling back to secondary", exc)
            return self._secondary.invoke(prompt).content


def get_llm(settings) -> ResilientLLM:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq

    primary = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
    )
    secondary = None
    if settings.groq_api_key:
        secondary = ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0,
        )
    return ResilientLLM(primary=primary, secondary=secondary)
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_llm.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Write the failing test** for the graph in `tests/test_graph.py` (fake LLM + real vector store)

```python
import tempfile

from rag.ingest import load_documents, chunk_documents
from rag.vectorstore import get_embeddings, build_vectorstore
from rag.graph import build_graph
from rag.config import get_settings


class _FakeLLM:
    def invoke(self, prompt: str) -> str:
        return "Access tokens expire after 60 minutes."


def _vs():
    docs = load_documents("docs/corpus")
    chunks = chunk_documents(docs, 400, 80)
    emb = get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    return build_vectorstore(chunks, emb, tempfile.mkdtemp(), "t")


def test_graph_returns_answer_and_documents():
    app = build_graph(_vs(), _FakeLLM(), get_settings())
    out = app.invoke({"question": "When do access tokens expire?"})
    assert "60 minutes" in out["answer"]
    assert len(out["documents"]) > 0
    assert out["confident"] is True
```

- [ ] **Step 6: Run to verify fail**

Run: `uv run pytest tests/test_graph.py -v`
Expected: FAIL (ModuleNotFoundError: rag.graph).

- [ ] **Step 7: Implement `src/rag/graph.py`**

```python
from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

ANSWER_PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
If the context does not contain the answer, say you don't know.

Context:
{context}

Question: {question}

Answer:"""


class AgentState(TypedDict, total=False):
    question: str
    documents: list[Document]
    answer: str
    groundedness: float
    confident: bool


def build_graph(vs, llm, settings):
    def retrieve(state: AgentState) -> AgentState:
        docs = vs.similarity_search(state["question"], k=settings.top_k)
        return {"documents": docs}

    def generate(state: AgentState) -> AgentState:
        context = "\n\n".join(d.page_content for d in state["documents"])
        prompt = ANSWER_PROMPT.format(context=context, question=state["question"])
        return {"answer": llm.invoke(prompt)}

    def grade(state: AgentState) -> AgentState:
        # Stub; replaced by real groundedness grading in Task 6.
        return {"groundedness": 1.0, "confident": True}

    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("grade", grade)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "grade")
    g.add_edge("grade", END)
    return g.compile()
```

- [ ] **Step 8: Run to verify pass**

Run: `uv run pytest tests/test_graph.py -v`
Expected: PASS (1 passed).

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "feat: add LangGraph retrieve/generate loop with LLM fallback"
```

---

### Task 5: RAGAS evaluation + test set

**Concept to teach in review:** *Agent evaluation* — measuring answer quality with numbers instead of vibes. *Faithfulness* = fraction of answer claims supported by context (hallucination detector). *Answer relevance* = does the answer address the question. *Context precision* = were retrieved chunks actually useful.

**Files:**
- Create: `eval/testset.json`
- Create: `src/rag/evaluate.py`
- Create: `scripts/run_eval.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `rag.graph`, `rag.config`, `rag.vectorstore`.
- Produces:
  - `evaluate.load_testset(path) -> list[dict]` each `{"question": str, "ground_truth": str}`.
  - `evaluate.build_eval_dataset(app, testset) -> dict` with keys `question`, `answer`, `contexts` (list[list[str]]), `ground_truth`.
  - `evaluate.run_ragas(dataset, llm, embeddings) -> dict[str, float]` returning `{"faithfulness", "answer_relevancy", "context_precision"}`.
  - `evaluate.assert_thresholds(scores, thresholds) -> list[str]` returning a list of failure messages (empty = pass).

- [ ] **Step 1: Create `eval/testset.json`** — 6–8 question/ground-truth pairs whose answers exist verbatim in the corpus. Example entries:

```json
[
  {"question": "How many API calls does the Free tier include per month?", "ground_truth": "1,000 API calls per month."},
  {"question": "How long until an access token expires?", "ground_truth": "60 minutes."},
  {"question": "How many approvals does a Production deployment require?", "ground_truth": "Two approvals."}
]
```
(Add 3–5 more covering the other facts in the corpus. Note to author: write these against facts you can see in `docs/corpus`.)

- [ ] **Step 2: Write the failing test** in `tests/test_evaluate.py` (deterministic parts only — no LLM)

```python
from rag.evaluate import load_testset, assert_thresholds


def test_testset_loads_with_required_keys():
    ts = load_testset("eval/testset.json")
    assert len(ts) >= 6
    assert all("question" in r and "ground_truth" in r for r in ts)


def test_threshold_failures_reported():
    scores = {"faithfulness": 0.5, "answer_relevancy": 0.9, "context_precision": 0.9}
    fails = assert_thresholds(scores, {"faithfulness": 0.7})
    assert len(fails) == 1 and "faithfulness" in fails[0]


def test_threshold_pass_empty():
    scores = {"faithfulness": 0.8}
    assert assert_thresholds(scores, {"faithfulness": 0.7}) == []
```

- [ ] **Step 3: Run to verify fail**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 4: Implement `src/rag/evaluate.py`**

```python
from __future__ import annotations

import json
from pathlib import Path


def load_testset(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_eval_dataset(app, testset: list[dict]) -> dict:
    questions, answers, contexts, truths = [], [], [], []
    for row in testset:
        out = app.invoke({"question": row["question"]})
        questions.append(row["question"])
        answers.append(out["answer"])
        contexts.append([d.page_content for d in out["documents"]])
        truths.append(row["ground_truth"])
    return {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": truths,
    }


def run_ragas(dataset: dict, llm, embeddings) -> dict[str, float]:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    result = evaluate(
        Dataset.from_dict(dataset),
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=llm,
        embeddings=embeddings,
    )
    df = result.to_pandas()
    return {
        "faithfulness": float(df["faithfulness"].mean()),
        "answer_relevancy": float(df["answer_relevancy"].mean()),
        "context_precision": float(df["context_precision"].mean()),
    }


def assert_thresholds(scores: dict[str, float], thresholds: dict[str, float]) -> list[str]:
    failures = []
    for metric, minimum in thresholds.items():
        value = scores.get(metric, 0.0)
        if value < minimum:
            failures.append(f"{metric}={value:.3f} below threshold {minimum}")
    return failures
```

- [ ] **Step 5: Run to verify pass**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: PASS (3 passed).

- [ ] **Step 6: Implement `scripts/run_eval.py`** (the full pipeline, run manually / in CI Tier 2)

```python
"""Run the RAGAS eval and exit non-zero if thresholds fail."""
import sys

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from rag.config import get_settings
from rag.graph import build_graph
from rag.llm import get_llm
from rag.vectorstore import get_embeddings, load_vectorstore
from rag.evaluate import load_testset, build_eval_dataset, run_ragas, assert_thresholds

THRESHOLDS = {"faithfulness": 0.7, "answer_relevancy": 0.7, "context_precision": 0.6}


def main() -> None:
    s = get_settings()
    emb = get_embeddings(s.embedding_model)
    vs = load_vectorstore(emb, s.chroma_dir, s.collection_name)
    app = build_graph(vs, get_llm(s), s)

    dataset = build_eval_dataset(app, load_testset("eval/testset.json"))

    judge = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=s.gemini_model, google_api_key=s.gemini_api_key, temperature=0)
    )
    judge_emb = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=s.gemini_api_key)
    )
    scores = run_ragas(dataset, judge, judge_emb)
    print("RAGAS scores:", scores)

    failures = assert_thresholds(scores, THRESHOLDS)
    if failures:
        print("EVAL FAILED:", *failures, sep="\n  ")
        sys.exit(1)
    print("EVAL PASSED")


if __name__ == "__main__":
    main()
```

Note: RAGAS needs an embeddings judge; the Gemini embedding endpoint is used only here (eval), not in retrieval. If the free embedding endpoint is unavailable, substitute the local `get_embeddings(...)` wrapped in `LangchainEmbeddingsWrapper`.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "feat: add RAGAS evaluation pipeline and test set"
```

---

### Task 6: Groundedness guardrail

**Concept to teach in review:** *Hallucination & guardrails* — an LLM will confidently state things not in the context. The guardrail adds one grading call: "is every claim supported by the context? score 0–1." Below the threshold we suppress the answer and say "not confident" — trustworthiness over coverage.

**Files:**
- Create: `src/rag/guardrail.py`
- Modify: `src/rag/graph.py` (replace the `grade` stub with real grading + conditional)
- Test: `tests/test_guardrail.py`, modify `tests/test_graph.py`

**Interfaces:**
- Consumes: `rag.llm`.
- Produces:
  - `guardrail.parse_score(text: str) -> float` — extracts a 0–1 float from an LLM grading reply (robust to extra prose).
  - `guardrail.grade_groundedness(llm, answer: str, contexts: list[str]) -> float`.
  - `guardrail.apply(groundedness: float, threshold: float) -> tuple[bool, str | None]` — returns `(confident, override_answer)`; override is the "not confident" string when not confident, else `None`.
  - Updated `graph.build_graph` uses these in the `grade` node.

- [ ] **Step 1: Write the failing test** in `tests/test_guardrail.py`

```python
from rag.guardrail import parse_score, apply

NOT_CONFIDENT = "I'm not confident enough to answer this from the documents."


def test_parse_score_from_messy_text():
    assert parse_score("Groundedness: 0.85 because ...") == 0.85
    assert parse_score("0.4") == 0.4
    assert parse_score("no number here") == 0.0


def test_apply_below_threshold_overrides():
    confident, override = apply(0.5, 0.7)
    assert confident is False
    assert override == NOT_CONFIDENT


def test_apply_at_or_above_threshold_passes():
    confident, override = apply(0.8, 0.7)
    assert confident is True
    assert override is None
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_guardrail.py -v`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `src/rag/guardrail.py`**

```python
from __future__ import annotations

import re

NOT_CONFIDENT = "I'm not confident enough to answer this from the documents."

GRADE_PROMPT = """You are a strict grader. Given the CONTEXT and an ANSWER, rate how fully
the answer's claims are supported by the context. Reply with ONLY a number from 0 to 1,
where 1 means every claim is supported and 0 means unsupported.

CONTEXT:
{context}

ANSWER:
{answer}

Score:"""


def parse_score(text: str) -> float:
    match = re.search(r"(?<![\d.])(0(?:\.\d+)?|1(?:\.0+)?)(?![\d])", text)
    if not match:
        return 0.0
    return max(0.0, min(1.0, float(match.group(1))))


def grade_groundedness(llm, answer: str, contexts: list[str]) -> float:
    prompt = GRADE_PROMPT.format(context="\n\n".join(contexts), answer=answer)
    return parse_score(llm.invoke(prompt))


def apply(groundedness: float, threshold: float) -> tuple[bool, str | None]:
    if groundedness < threshold:
        return False, NOT_CONFIDENT
    return True, None
```

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_guardrail.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Replace the `grade` node** in `src/rag/graph.py`. Add import `from rag.guardrail import grade_groundedness, apply` at top, and replace the stub `grade` function body with:

```python
    def grade(state: AgentState) -> AgentState:
        contexts = [d.page_content for d in state["documents"]]
        score = grade_groundedness(llm, state["answer"], contexts)
        confident, override = apply(score, settings.groundedness_threshold)
        result: AgentState = {"groundedness": score, "confident": confident}
        if override is not None:
            result["answer"] = override
        return result
```

- [ ] **Step 6: Update `tests/test_graph.py`** — the `_FakeLLM` now serves both generate and grade calls. Make it return a high score for the grade prompt:

```python
class _FakeLLM:
    def invoke(self, prompt: str) -> str:
        if prompt.strip().startswith("You are a strict grader"):
            return "1.0"
        return "Access tokens expire after 60 minutes."
```

Add a new test asserting the guardrail fires:

```python
class _LowGradeLLM:
    def invoke(self, prompt: str) -> str:
        if prompt.strip().startswith("You are a strict grader"):
            return "0.1"
        return "Some unsupported claim."


def test_guardrail_blocks_low_groundedness():
    from rag.guardrail import NOT_CONFIDENT
    app = build_graph(_vs(), _LowGradeLLM(), get_settings())
    out = app.invoke({"question": "When do access tokens expire?"})
    assert out["confident"] is False
    assert out["answer"] == NOT_CONFIDENT
```

- [ ] **Step 7: Run the full graph test file**

Run: `uv run pytest tests/test_graph.py -v`
Expected: PASS (2 passed).

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "feat: add groundedness guardrail that refuses low-confidence answers"
```

---

### Task 7: FastAPI service

**Files:**
- Create: `src/rag/api.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `rag.graph`, `rag.config`, `rag.vectorstore`, `rag.llm`.
- Produces: FastAPI `app` with `GET /health` -> `{"status": "ok"}` and `POST /query` body `{"question": str}` -> `{"answer": str, "confident": bool, "groundedness": float, "sources": list[str]}`. The compiled graph is built once at startup and stored on `app.state`; a dependency override lets tests inject a fake graph.

- [ ] **Step 1: Write the failing test** in `tests/test_api.py` (uses FastAPI TestClient + injected fake graph; no LLM)

```python
from fastapi.testclient import TestClient

from rag.api import create_app


class _FakeApp:
    def invoke(self, state):
        class _Doc:
            metadata = {"source": "auth.md"}
        return {
            "answer": "Access tokens expire after 60 minutes.",
            "confident": True,
            "groundedness": 0.9,
            "documents": [_Doc()],
        }


def _client():
    return TestClient(create_app(graph=_FakeApp()))


def test_health():
    assert _client().get("/health").json() == {"status": "ok"}


def test_query_returns_answer_and_sources():
    r = _client().post("/query", json={"question": "When do tokens expire?"})
    body = r.json()
    assert body["confident"] is True
    assert "60 minutes" in body["answer"]
    assert body["sources"] == ["auth.md"]
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_api.py -v`
Expected: FAIL (ModuleNotFoundError).

- [ ] **Step 3: Implement `src/rag/api.py`**

```python
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    confident: bool
    groundedness: float
    sources: list[str]


def _build_default_graph():
    from rag.config import get_settings
    from rag.graph import build_graph
    from rag.llm import get_llm
    from rag.vectorstore import get_embeddings, load_vectorstore

    s = get_settings()
    emb = get_embeddings(s.embedding_model)
    vs = load_vectorstore(emb, s.chroma_dir, s.collection_name)
    return build_graph(vs, get_llm(s), s)


def create_app(graph=None) -> FastAPI:
    app = FastAPI(title="Evaluated RAG Agent")

    @app.on_event("startup")
    def _startup() -> None:
        app.state.graph = graph or _build_default_graph()

    if graph is not None:
        app.state.graph = graph

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        out = app.state.graph.invoke({"question": req.question})
        sources = sorted({d.metadata.get("source", "") for d in out.get("documents", [])})
        return QueryResponse(
            answer=out["answer"],
            confident=out.get("confident", True),
            groundedness=out.get("groundedness", 0.0),
            sources=[s for s in sources if s],
        )

    return app


app = create_app() if __name__ != "__main__" else None
```

Note: expose a module-level `app` for uvicorn by adding at the bottom (replace the last line):

```python
app = create_app()
```
Only do this if importing `rag.api` without a built index is acceptable; otherwise keep lazy. For Tier 1 tests we always pass a fake graph, so the module-level `app = create_app()` must NOT eagerly build the real graph. The `startup` hook handles real building only when uvicorn runs. Keep `app = create_app()` at the bottom.

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_api.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Smoke-run the server (manual, optional with keys)**

Run: `uv run uvicorn rag.api:app --port 8000` then `curl localhost:8000/health`
Expected: `{"status":"ok"}`.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: add FastAPI service with /health and /query"
```

---

### Task 8: GitHub Actions two-tier CI

**Files:**
- Create: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: pytest markers from Task 1, `scripts/build_index.py`, `scripts/run_eval.py`.
- Produces: two jobs — `tests` (every push/PR, no secrets, runs non-llm tests) and `eval` (runs after tests, only if `GEMINI_API_KEY` secret is present; builds index, runs RAGAS, fails on thresholds).

- [ ] **Step 1: Create `.github/workflows/ci.yml`**

```yaml
name: CI

on:
  push:
  pull_request:

jobs:
  tests:
    name: Tier 1 - deterministic tests
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv python install 3.11
      - run: uv sync --extra dev --extra eval
      - name: Lint
        run: uv run ruff check .
      - name: Run Tier 1 tests (no LLM)
        run: uv run pytest -v -m "not llm"

  eval:
    name: Tier 2 - RAGAS eval (gated)
    needs: tests
    runs-on: ubuntu-latest
    if: ${{ github.event_name == 'push' }}
    env:
      GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
      GROQ_API_KEY: ${{ secrets.GROQ_API_KEY }}
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv python install 3.11
      - run: uv sync --extra dev --extra eval
      - name: Skip if no API key
        id: guard
        run: |
          if [ -z "$GEMINI_API_KEY" ]; then
            echo "No GEMINI_API_KEY secret set; skipping eval."
            echo "run=false" >> "$GITHUB_OUTPUT"
          else
            echo "run=true" >> "$GITHUB_OUTPUT"
          fi
      - name: Build index
        if: steps.guard.outputs.run == 'true'
        run: uv run python scripts/build_index.py
      - name: Run RAGAS eval with thresholds
        if: steps.guard.outputs.run == 'true'
        run: uv run python scripts/run_eval.py
```

- [ ] **Step 2: Validate YAML locally**

Run: `uv run python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/ci.yml')); print('yaml ok')"`
Expected: prints "yaml ok" (add `pyyaml` via `uv run --with pyyaml` if needed).

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "ci: add two-tier GitHub Actions (tests + gated RAGAS eval)"
```

---

### Task 9: Hugging Face Spaces deployment + README

**Files:**
- Create: `app.py` (HF Spaces entrypoint — minimal Gradio UI over the graph)
- Create: `requirements.txt` (HF Spaces installs from this)
- Create: `Dockerfile` (optional, for FastAPI-on-Spaces path)
- Modify: `README.md` (full quickstart, architecture, eval, deployment)

**Interfaces:**
- Consumes: `rag.graph` and friends.
- Produces: a runnable HF Space and complete documentation.

- [ ] **Step 1: Create `requirements.txt`** mirroring `pyproject.toml` runtime + `gradio>=4.0.0` (HF Spaces reads this file).

- [ ] **Step 2: Create `app.py`** (Gradio Space entrypoint that builds the index on first run if missing)

```python
import os
import gradio as gr

from rag.config import get_settings
from rag.graph import build_graph
from rag.llm import get_llm
from rag.vectorstore import get_embeddings, load_vectorstore, build_vectorstore
from rag.ingest import load_documents, chunk_documents


def _get_app():
    s = get_settings()
    emb = get_embeddings(s.embedding_model)
    if not os.path.exists(s.chroma_dir):
        chunks = chunk_documents(load_documents("docs/corpus"), s.chunk_size, s.chunk_overlap)
        vs = build_vectorstore(chunks, emb, s.chroma_dir, s.collection_name)
    else:
        vs = load_vectorstore(emb, s.chroma_dir, s.collection_name)
    return build_graph(vs, get_llm(s), s)


APP = _get_app()


def answer(question: str):
    out = APP.invoke({"question": question})
    sources = ", ".join(sorted({d.metadata.get("source", "") for d in out["documents"]}))
    tag = "✅ confident" if out["confident"] else "⚠️ not confident"
    return f"{out['answer']}\n\n[{tag} · groundedness={out['groundedness']:.2f} · sources: {sources}]"


demo = gr.Interface(fn=answer, inputs="text", outputs="text", title="Evaluated RAG Agent")

if __name__ == "__main__":
    demo.launch()
```

- [ ] **Step 3: Write the HF Spaces deployment section into `README.md`.** Include exactly:
  1. Create a free account at huggingface.co, then **New Space** → SDK: **Gradio** → free CPU hardware.
  2. Push this repo to the Space's git remote (or connect GitHub). The Space root must contain `app.py` and `requirements.txt`.
  3. In the Space **Settings → Variables and secrets**, add `GEMINI_API_KEY` (and optionally `GROQ_API_KEY`).
  4. The Space builds automatically; first boot builds the Chroma index from `docs/corpus`.
  5. Note the free-tier cold-start (model download) takes a minute on first run.

- [ ] **Step 4: Complete the rest of `README.md`** — badges, architecture diagram (reuse spec ASCII), local quickstart (`uv sync`, `uv run python scripts/build_index.py`, `uv run uvicorn rag.api:app`), how to run tests (`uv run pytest -m "not llm"`), how to run the eval (`uv run python scripts/run_eval.py`), and an explanation paragraph each for RAG, evaluation, hallucination, and guardrails (plain English, interview-ready).

- [ ] **Step 5: Final full test run + lint**

Run: `uv run ruff check . && uv run pytest -v -m "not llm"`
Expected: lint clean, all Tier 1 tests pass.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: add Hugging Face Spaces deployment and complete README"
```

---

## Self-Review notes

- **Spec coverage:** corpus+chunking (T2), Chroma+embeddings (T3), LangGraph loop (T4), RAGAS faithfulness/relevance/precision (T5), guardrail (T6), FastAPI (T7), GH Actions two-tier (T8), HF Spaces (T9), teaching moments embedded per task. All spec sections mapped.
- **Type consistency:** `AgentState` keys (`question/documents/answer/groundedness/confident`) used consistently across T4, T6, T7. `apply()` returns `(bool, str|None)` used in graph T6 and tested T6. `retrieve(vs, query, k)` defined T3, used via `similarity_search` directly in graph (equivalent; graph calls `vs.similarity_search` to avoid a thin wrapper dependency).
- **Determinism:** all Tier 1 tests use fakes or local embeddings; no test calls Gemini/Groq. LLM-only paths (`scripts/run_eval.py`) are exercised in CI Tier 2 only.
- **Known follow-ups for executor:** if `langchain-text-splitters` import fails, add the dep (noted in T2). If Gemini embedding endpoint is unavailable for RAGAS, swap to local embeddings wrapper (noted in T5). The `@app.on_event("startup")` API may warn as deprecated on newer FastAPI; acceptable, or migrate to lifespan if the executor prefers.

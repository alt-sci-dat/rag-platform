"""Shared fixtures.

Tests run against the real FastAPI app, a real on-disk ChromaDB in a temp dir
(or Postgres + pgvector when VECTOR_BACKEND=pgvector and VECTOR_DATABASE_URL are
set, as in CI), and the offline hash embedder. Only the Groq call is stubbed. Auth runs in dev
mode with real signed tokens.
"""

import os
import tempfile

# Must be set before app.config is imported anywhere.
_CHROMA_DIR = tempfile.mkdtemp(prefix="docchat-test-chroma-")
os.environ["CHROMA_PATH"] = _CHROMA_DIR
os.environ["EMBED_MODEL"] = "hash"
os.environ["GROQ_API_KEY"] = "test-key"
os.environ["AUTH_MODE"] = "dev"
os.environ["DEV_JWT_SECRET"] = "test-only-dev-secret-0123456789abcdef"
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"  # rate limiting has its own tests

import fitz  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import app.engine as engine  # noqa: E402
from app.main import app  # noqa: E402
from tests.auth_helpers import token_headers  # noqa: E402


def make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def pdf_bytes():
    return make_pdf


@pytest.fixture
def llm_calls(monkeypatch):
    """Stub the Groq call. Returns the list of message payloads it received."""
    calls: list[list[dict]] = []

    def fake_call(self, messages):
        calls.append(messages)
        return "The repo rate is 6.50% [1]."

    from app.rag import RAGEngine

    monkeypatch.setattr(RAGEngine, "_call_llm", fake_call)
    monkeypatch.setattr("app.rag.RateLimiter.wait", lambda self: None)
    return calls


@pytest.fixture
def client(llm_calls):
    """A client authenticated as the user "alice" (pass headers= to act as someone else)."""
    with TestClient(app, headers=token_headers("alice")) as c:
        yield c
        # Each test starts from an empty store.
        _empty_store()


def _empty_store() -> None:
    if engine.collection is not None:  # Chroma
        ids = engine.collection.get(include=[])["ids"]
        if ids:
            engine.collection.delete(ids=ids)
    elif engine.store is not None and engine.rag_engine is not None:  # pgvector
        from sqlalchemy import text

        with engine.store.db.engine.begin() as conn:  # type: ignore[attr-defined]
            conn.execute(text("DELETE FROM rag_chunks WHERE collection = :c"),
                         {"c": engine.rag_engine.collection})


@pytest.fixture
def as_user():
    """Returns ``token_headers``: ``as_user("bob", ["admin"])`` -> Authorization header."""
    return token_headers

"""VECTOR_BACKEND=pgvector: the shared retrieval store behind the graph."""

import dataclasses
import os

import pytest
from langchain_core.documents import Document
from ragplatform.retrieval import MemoryVectorStore

from rag.api import _index_check
from rag.config import get_settings
from rag.vectorstore import PlatformVectorStore, make_pgvector_store

PG_URL = os.getenv("EVAL_TEST_PGVECTOR_URL") or os.getenv("PLATFORM_TEST_PGVECTOR_URL")


class _Emb:
    """Two-dimensional toy embeddings: 'token' texts point one way, others the other."""

    def embed_query(self, text):
        return [1.0, 0.0] if "token" in text else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


CHUNKS = [
    Document(page_content="Access tokens expire after 60 minutes.", metadata={"source": "auth.md"}),
    Document(page_content="Invoices are sent monthly.", metadata={"source": "billing.md"}),
]


def _check(vs):
    assert vs.count() == 0
    with pytest.raises(RuntimeError, match="empty"):
        _index_check(vs, "docs")()
    vs.upsert(CHUNKS, ["a", "b"])
    docs = vs.similarity_search("when do tokens expire", k=1)
    assert [d.metadata["source"] for d in docs] == ["auth.md"]
    assert docs[0].page_content.startswith("Access tokens")
    assert vs.count() == 2 and vs.ids() == {"a", "b"}
    _index_check(vs, "docs")()
    assert vs.delete(["b"]) == 1
    assert vs.count() == 1


def test_platform_store_serves_the_graph_in_memory():
    _check(PlatformVectorStore(MemoryVectorStore(), _Emb(), "docs"))


def test_platform_store_on_pgvector():
    if not PG_URL:
        pytest.skip("needs EVAL_TEST_PGVECTOR_URL (Postgres with pgvector)")
    import uuid

    s = dataclasses.replace(get_settings(), vector_backend="pgvector",
                            vector_database_url=PG_URL,
                            collection_name=f"eval-{uuid.uuid4().hex[:8]}")
    _check(make_pgvector_store(s, _Emb()))


def test_pgvector_needs_a_database_url():
    s = dataclasses.replace(get_settings(), vector_backend="pgvector", vector_database_url=None)
    with pytest.raises(ValueError, match="DATABASE_URL"):
        make_pgvector_store(s, _Emb())


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("VECTOR_BACKEND", "faiss")
    with pytest.raises(ValueError, match="VECTOR_BACKEND"):
        get_settings()

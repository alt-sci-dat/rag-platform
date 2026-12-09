import numpy as np
import pytest

from app.engine import HashEmbedder, collection_name_for
from app.ingest import chunk_page
from app.rag import LRUCache, build_context, parse_citations


def test_engine_globals_are_read_at_request_time():
    """Regression: main.py used to copy engine globals while they were still None."""
    import app.main as main

    for name in ("rag_engine", "collection", "embedder"):
        assert not hasattr(main, name), f"app.main must not import engine.{name} by value"


def test_hash_embedder_shapes_and_norm():
    e = HashEmbedder()
    one = e.encode("hello world")
    many = e.encode(["hello world", "goodbye"])
    assert one.shape == (384,)
    assert many.shape == (2, 384)
    assert np.isclose(np.linalg.norm(one), 1.0)
    # A single-item list stays 2-D (the old embedder returned 1-D here and broke ingest).
    assert e.encode(["only one"]).shape == (1, 384)


def test_collection_name_is_per_model():
    assert collection_name_for("all-MiniLM-L6-v2") != collection_name_for("hash")
    assert collection_name_for("sentence-transformers/all-MiniLM-L6-v2") == "docchat-all-minilm-l6-v2"


def test_chunk_ids_include_owner_and_overlap(monkeypatch):
    monkeypatch.setattr("app.ingest.settings.chunk_size", 10)
    monkeypatch.setattr("app.ingest.settings.chunk_overlap", 2)
    text = " ".join(f"word{i}" for i in range(40))
    chunks = chunk_page(text, 3, "f.pdf", "sess1")
    assert len(chunks) > 1
    assert all(c["chunk_id"].startswith("sess1:f.pdf_p3_c") for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_parse_citations_ignores_out_of_range_refs():
    chunks = [{"metadata": {"chunk_id": "c1", "filename": "a.pdf", "page_number": 2}, "document": "text"}]
    _, cites = parse_citations("see [1] and [7]", chunks)
    assert [c.chunk_id for c in cites] == ["c1"]
    assert "[1] (a.pdf, page 2)" in build_context(chunks)


def test_parse_citations_accepts_lenticular_markers():
    """gpt-oss cites as 【1】 or 【2†source】; those must count and read as [n]."""
    chunks = [
        {"metadata": {"chunk_id": f"c{i}", "filename": "a.pdf", "page_number": i}, "document": "text"}
        for i in (1, 2)
    ]
    answer, cites = parse_citations("Refunds within 30 days【1】. Monthly is not【2†source】.", chunks)
    assert answer == "Refunds within 30 days [1]. Monthly is not [2]."
    assert sorted(c.chunk_id for c in cites) == ["c1", "c2"]


def test_lru_cache_eviction_and_invalidation():
    c = LRUCache(capacity=2)
    c.put(("a", "q1"), 1)
    c.put(("b", "q1"), 2)
    c.put(("a", "q2"), 3)
    assert c.get(("a", "q1")) is None  # evicted
    c.invalidate_owner("a")
    assert c.get(("a", "q2")) is None
    assert c.get(("b", "q1")) == 2


@pytest.mark.model
def test_minilm_embedder_is_semantic():
    """Loads the real all-MiniLM-L6-v2 model. Run with: pytest -m model"""
    from app.engine import SentenceTransformerEmbedder

    e = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    q, near, far = e.encode(["central bank interest rate", "RBI repo rate decision", "monsoon rainfall"])
    assert q.shape == (384,)
    assert float(q @ near) > float(q @ far)

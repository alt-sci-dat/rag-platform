"""Production deployment pieces: readiness, shared state in Redis, Chroma client, backups.

Tests that need real services run when TEST_REDIS_URL / CHROMA_TEST_HOST are set
(CI starts Valkey and Chroma as service containers) and are skipped otherwise.
"""

import gzip
import importlib.util
import os
import uuid
from pathlib import Path

import chromadb
import pytest
from ragplatform.http import RateLimiter, RedisRateLimiter, build_rate_limiter
from ragplatform.retrieval import ChromaVectorStore

import app.engine as engine
import app.main as main
from app.config import settings
from app.models import ChatResponse, Citation
from app.rag import FAKE_ANSWER, LRUCache, RAGEngine
from app.state import MemoryHistory, RedisAnswerCache, RedisHistory, build_state

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("chroma_backup", ROOT / "scripts" / "chroma_backup.py")
chroma_backup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chroma_backup)

REDIS_URL = os.getenv("TEST_REDIS_URL")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="needs TEST_REDIS_URL")


class _DownRedis:
    """A client whose every call fails, like Redis during an outage."""

    def __getattr__(self, name):
        def fail(*_a, **_k):
            raise ConnectionError("redis down")

        return fail

    def register_script(self, _):
        def run(**_kwargs):
            raise ConnectionError("redis down")

        return run


# --- /ready -------------------------------------------------------------------------


def test_ready_ok_with_embedded_store(client):
    r = client.get("/ready", headers={"Authorization": ""})  # unauthenticated, for probes
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"vector_store": "ok"}}


def test_ready_503_when_vector_store_fails(client, monkeypatch):
    def broken():
        raise RuntimeError("chroma://secret-host down")

    monkeypatch.setattr(engine, "check_vector_store", broken)
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"] == {"vector_store": "failed"}
    assert "secret" not in r.text
    assert client.get("/health").status_code == 200  # liveness unaffected


def test_ready_treats_redis_outage_as_degraded(client, monkeypatch):
    monkeypatch.setattr(settings, "redis_url", "redis://down:6379/0")
    monkeypatch.setattr(main, "_redis_check", lambda: (_ for _ in ()).throw(ConnectionError()))
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["checks"]["redis"] == "degraded"


def test_engine_recovers_after_collection_is_recreated(client, pdf_bytes):
    if engine.collection is None:
        pytest.skip("Chroma behaviour: VECTOR_BACKEND is not chroma")
    name = engine.collection.name
    engine.chroma_client.delete_collection(name)
    with pytest.raises(Exception):  # noqa: B017 - chromadb's not-found type varies by version
        engine.check_vector_store()
    assert client.get("/ready").status_code == 503
    # Restored (re-created with a new id): readiness and requests work again on
    # every replica without a restart, even before its next readiness probe.
    fresh = engine.chroma_client.create_collection(name, metadata={"hnsw:space": "cosine"})
    fresh.add(ids=["x"], embeddings=[[0.0] * 383 + [1.0]], documents=["d"],
              metadatas=[{"owner": "other", "filename": "f.pdf", "page_number": 1}])
    assert engine.rag_engine.get_chunk_count("other") == 1
    engine.check_vector_store()
    r = client.post("/upload",
                    files=[("files", ("a.pdf", pdf_bytes(["The repo rate is 6.5%."]), "application/pdf"))])
    assert r.status_code == 200


# --- retrieval ----------------------------------------------------------------------------


class _ShortANN:
    """Wraps a collection whose approximate search misses most of a user's chunks."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def query(self, **kwargs):
        res = self._inner.query(**{**kwargs, "n_results": 1})
        return res


def test_retrieve_falls_back_to_exact_search_when_ann_comes_back_short(tmp_path, monkeypatch):
    from app.engine import HashEmbedder

    monkeypatch.setattr(settings, "top_k", 3)
    emb = HashEmbedder()
    col = chromadb.PersistentClient(path=str(tmp_path)).create_collection(
        "exact-test", metadata={"hnsw:space": "cosine"}
    )
    texts = ["the repo rate is 6.5 percent", "invoices go out monthly", "the repo rate rose",
             "support hours are 9 to 6", "unrelated text about cats"]
    col.add(ids=[f"c{i}" for i in range(5)], embeddings=emb.encode(texts).tolist(),
            documents=texts, metadatas=[{"owner": "s"}] * 5)
    col.add(ids=["other"], embeddings=emb.encode(["the repo rate is 6.5 percent"]).tolist(),
            documents=["the repo rate is 6.5 percent"], metadatas=[{"owner": "x"}])
    rag = RAGEngine(ChromaVectorStore({"exact-test": _ShortANN(col)}), emb, "exact-test")
    chunks = rag.retrieve("what is the repo rate", "s")
    assert len(chunks) == 3
    assert {c["id"] for c in chunks} <= {f"c{i}" for i in range(5)}  # never another user
    assert chunks[0]["document"].startswith("the repo rate")
    assert [c["distance"] for c in chunks] == sorted(c["distance"] for c in chunks)


def test_retrieve_with_fewer_chunks_than_k_does_not_fall_back(tmp_path, monkeypatch):
    from app.engine import HashEmbedder

    monkeypatch.setattr(settings, "top_k", 5)
    emb = HashEmbedder()
    col = chromadb.PersistentClient(path=str(tmp_path)).create_collection("small-test")
    col.add(ids=["a"], embeddings=emb.encode(["only chunk"]).tolist(), documents=["only chunk"],
            metadatas=[{"owner": "s"}])
    store = ChromaVectorStore({"small-test": col})
    rag = RAGEngine(store, emb, "small-test")
    real_search = store.search

    def search(*args, exact=False, **kwargs):
        assert not exact, "unexpected fallback"
        return real_search(*args, **kwargs)

    monkeypatch.setattr(store, "search", search)
    assert [c["id"] for c in rag.retrieve("chunk", "s")] == ["a"]


# --- LLM_PROVIDER=fake and LLM pacing -------------------------------------------------


def test_fake_llm_provider_answers_without_network(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "fake")
    rag = RAGEngine(None, None)
    assert rag._call_llm([{"role": "user", "content": "hi"}]) == FAKE_ANSWER


def test_llm_min_interval_zero_disables_pacing():
    from app.rag import RateLimiter as Pacer

    pacer = Pacer(min_interval=0)
    pacer.wait()
    pacer.wait()  # returns immediately


# --- shared state -----------------------------------------------------------------------


def test_build_state_defaults_to_memory():
    history, cache = build_state("", 60)
    assert isinstance(history, MemoryHistory) and isinstance(cache, LRUCache)


def test_memory_history_keeps_last_turns():
    h = MemoryHistory()
    for i in range(10):
        h.append("s", [{"role": "user", "content": str(i)}, {"role": "assistant", "content": "a"}])
    turns = h.get("s")
    assert len(turns) == 12 and turns[0]["content"] == "4"
    h.clear("s")
    assert h.get("s") == []


def test_redis_state_degrades_when_redis_is_down():
    h = RedisHistory(_DownRedis(), 60)
    c = RedisAnswerCache(_DownRedis(), 60)
    h.append("s", [{"role": "user", "content": "q"}])
    assert h.get("s") == []
    c.put(("s", "q"), ChatResponse(answer="a", citations=[]))
    assert c.get(("s", "q")) is None
    c.invalidate_owner("s")
    h.clear("s")


def test_redis_rate_limiter_falls_back_to_local_limits():
    limiter = RedisRateLimiter(2, _DownRedis())
    assert limiter.acquire("k") == 0 and limiter.acquire("k") == 0
    assert limiter.acquire("k") > 0


def test_build_rate_limiter_without_redis_is_in_process():
    assert isinstance(build_rate_limiter(5, ""), RateLimiter)


@needs_redis
def test_history_and_cache_are_shared_between_replicas():
    sid = f"s-{uuid.uuid4().hex}"
    a_hist, a_cache = build_state(REDIS_URL, 60)
    b_hist, b_cache = build_state(REDIS_URL, 60)
    a_hist.append(sid, [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}])
    assert [m["content"] for m in b_hist.get(sid)] == ["q1", "a1"]

    resp = ChatResponse(
        answer="a [1]", citations=[Citation(chunk_id="c", filename="f.pdf", page=1, snippet="s")]
    )
    a_cache.put((sid, "q1"), resp)
    assert b_cache.get((sid, "q1")) == resp
    b_cache.invalidate_owner(sid)  # e.g. a new upload handled by replica B
    assert a_cache.get((sid, "q1")) is None

    b_hist.clear(sid)
    assert a_hist.get(sid) == []


@needs_redis
def test_redis_rate_limiter_shares_one_budget():
    a, b = build_rate_limiter(3, REDIS_URL), build_rate_limiter(3, REDIS_URL)
    key = f"k-{uuid.uuid4().hex}"
    assert [a.acquire(key), b.acquire(key), a.acquire(key)] == [0, 0, 0]
    assert 0 < b.acquire(key) <= 20.5


# --- Chroma client and backups ----------------------------------------------------------


def test_http_client_when_chroma_host_set(monkeypatch):
    seen = {}
    monkeypatch.setattr(chromadb, "HttpClient", lambda **kw: seen.update(kw) or "http")
    monkeypatch.setattr(settings, "chroma_host", "chroma")
    monkeypatch.setattr(settings, "chroma_auth_token", "t0k")
    assert engine.make_chroma_client() == "http"
    assert seen["host"] == "chroma" and seen["headers"] == {"Authorization": "Bearer t0k"}


def _seed(client, n=1100):
    col = client.get_or_create_collection("docchat-test", metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=[f"id-{i}" for i in range(n)],
        embeddings=[[float(i % 5), 1.0, 0.5] for i in range(n)],
        documents=[f"chunk {i}" for i in range(n)],
        metadatas=[{"owner": f"s{i % 3}", "filename": "a.pdf", "page_number": 1} for i in range(n)],
    )


def _roundtrip(src, dst, tmp_path):
    _seed(src)
    out = tmp_path / "b.jsonl.gz"
    assert chroma_backup.export(src, str(out), ["docchat-test"]) == {"docchat-test": 1100}
    assert chroma_backup.restore(dst, str(out), replace=True) == {"docchat-test": 1100}
    col = dst.get_collection("docchat-test")
    assert col.count() == 1100
    assert len(col.get(where={"owner": "s1"}, include=[])["ids"]) == 367
    got = col.get(ids=["id-9"], include=["embeddings", "documents"])
    assert got["documents"] == ["chunk 9"]
    assert [round(x, 3) for x in list(got["embeddings"][0])] == [4.0, 1.0, 0.5]


def test_backup_roundtrip_embedded(tmp_path):
    _roundtrip(chromadb.PersistentClient(path=str(tmp_path / "a")),
               chromadb.PersistentClient(path=str(tmp_path / "b")), tmp_path)


def test_backup_verify_detects_truncation(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "a"))
    _seed(client, n=5)
    out = tmp_path / "b.jsonl.gz"
    chroma_backup.export(client, str(out), None)
    lines = gzip.open(out, "rt").read().splitlines()
    with gzip.open(tmp_path / "bad.jsonl.gz", "wt") as fh:
        fh.write("\n".join(lines[:-2]) + "\n")
    with pytest.raises(SystemExit):
        chroma_backup.verify(str(tmp_path / "bad.jsonl.gz"))


@pytest.mark.skipif(not os.getenv("CHROMA_TEST_HOST"), reason="needs CHROMA_TEST_HOST")
def test_backup_roundtrip_with_chroma_server(tmp_path):
    server = chromadb.HttpClient(
        host=os.environ["CHROMA_TEST_HOST"], port=int(os.getenv("CHROMA_TEST_PORT", "8000"))
    )
    if "docchat-test" in chroma_backup.collection_names(server):
        server.delete_collection("docchat-test")
    _roundtrip(server, chromadb.PersistentClient(path=str(tmp_path / "b")), tmp_path)


def test_metrics_is_not_public():
    """/metrics has no auth, so the public entry points must not route it."""
    import yaml

    nginx = (ROOT / "deploy" / "nginx" / "nginx.conf").read_text()
    assert "location = /metrics" in nginx and "return 404" in nginx
    ingress = yaml.safe_load((ROOT / "deploy" / "k8s" / "base" / "ingress.yaml").read_text())
    paths = [p["path"] for r in ingress["spec"]["rules"] for p in r["http"]["paths"]]
    assert "/" not in paths and "/metrics" not in paths
    assert {"/chat", "/upload", "/health"} <= set(paths)


def test_ready_check_does_not_use_the_shared_threadpool(client, monkeypatch):
    """Uploads saturating the request threadpool must not make /ready time out."""
    import threading

    seen = []
    monkeypatch.setattr(engine, "check_vector_store", lambda: seen.append(threading.current_thread().name))
    assert client.get("/ready").status_code == 200
    assert seen and seen[0].startswith("ready")


# --- moving to pgvector -----------------------------------------------------------------


def test_migrate_to_pgvector_copies_chunks_and_tenants(monkeypatch, tmp_path, capsys):
    url = os.getenv("VECTOR_DATABASE_URL") or os.getenv("DOCCHAT_TEST_PGVECTOR_URL")
    if not url or not url.startswith("postgresql"):
        pytest.skip("needs a Postgres with pgvector (VECTOR_DATABASE_URL)")
    from ragplatform.db import Database
    from ragplatform.retrieval import PgVectorStore

    spec = importlib.util.spec_from_file_location(
        "migrate_to_pgvector", ROOT / "scripts" / "migrate_to_pgvector.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    client = chromadb.PersistentClient(path=str(tmp_path))
    name = f"migrate-{uuid.uuid4().hex[:8]}"
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    col.add(ids=["old", "new"], embeddings=[[1.0, 0.0], [0.0, 1.0]],
            documents=["legacy chunk", "acme chunk"],
            metadatas=[{"owner": "u1", "filename": "a.pdf"},
                       {"owner": "u2", "filename": "b.pdf", "tenant": "acme"}])
    monkeypatch.setattr(mod, "make_chroma_client", lambda: client)
    assert mod.main(["--database-url", url, "--collection", name]) == 0
    out = capsys.readouterr().out
    assert "tenant acme: 1" in out and "tenant default: 1" in out
    pg = PgVectorStore(Database(url))
    assert [h.id for h in pg.search("acme", name, [0.0, 1.0], 5)] == ["new"]
    assert [h.id for h in pg.search("default", name, [0.0, 1.0], 5)] == ["old"]

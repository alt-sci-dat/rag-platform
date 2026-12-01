"""Production deployment pieces: readiness, shared rate limits, Chroma client, backups.

Tests marked with TEST_REDIS_URL / CHROMA_TEST_HOST run against real services when those
variables are set (CI starts Valkey and Chroma as service containers); otherwise
they are skipped.
"""

import dataclasses
import importlib.util
import os
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag.api import create_app
from ragplatform.identity import AuthConfig, mint_dev_token
from rag.config import get_settings
from rag.llm import FakeLLM, get_llm
from ragplatform.http import RateLimiter, RedisRateLimiter, build_rate_limiter
from rag.vectorstore import make_chroma_client

ROOT = Path(__file__).resolve().parent.parent
AUTH_CFG = AuthConfig(mode="dev", dev_secret="test-secret-" + "x" * 32)
AUTH = {"Authorization": f"Bearer {mint_dev_token(AUTH_CFG, 'alice')}"}


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


chroma_backup = _load_script("chroma_backup")


class _Graph:
    def invoke(self, state):
        return {"answer": "ok", "confident": True, "groundedness": 1.0, "documents": []}


def _settings(**overrides):
    base = dataclasses.replace(get_settings(), auth=AUTH_CFG, rate_limit_per_minute=0)
    return dataclasses.replace(base, **overrides)


# --- /ready -------------------------------------------------------------------


def test_ready_ok_when_all_checks_pass():
    app = create_app(graph=_Graph(), settings=_settings(), ready_checks={"dep": lambda: None})
    with TestClient(app) as c:
        r = c.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready", "checks": {"dep": "ok"}}


def test_ready_503_names_failing_check_without_leaking_detail():
    def broken():
        raise RuntimeError("secret connection string")

    app = create_app(
        graph=_Graph(), settings=_settings(), ready_checks={"ok": lambda: None, "db": broken}
    )
    with TestClient(app) as c:
        r = c.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"] == {"ok": "ok", "db": "failed"}
    assert "secret" not in r.text


def test_ready_needs_no_api_key_and_health_stays_dependency_free():
    def broken():
        raise RuntimeError("down")

    app = create_app(graph=_Graph(), settings=_settings(), ready_checks={"db": broken})
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").status_code == 503


def test_index_check_recovers_after_collection_is_recreated(tmp_path):
    import chromadb
    from langchain_chroma import Chroma

    from rag.api import _index_check

    client = chromadb.PersistentClient(path=str(tmp_path))
    client.create_collection("docs").add(ids=["a"], embeddings=[[1.0, 0.0]], documents=["x"])
    vs = Chroma(client=client, collection_name="docs", embedding_function=None)
    check = _index_check(vs, "docs")
    check()
    client.delete_collection("docs")
    with pytest.raises(Exception):
        check()  # gone: not ready
    client.create_collection("docs").add(ids=["b"], embeddings=[[0.0, 1.0]], documents=["y"])
    check()  # restored under a new id: ready again


class _Emb:
    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


def test_search_recovers_after_collection_is_recreated(tmp_path):
    import chromadb

    from rag.vectorstore import load_vectorstore

    client = chromadb.PersistentClient(path=str(tmp_path))
    client.create_collection("docs").add(ids=["a"], embeddings=[[1.0, 0.0]], documents=["old"])
    vs = load_vectorstore(_Emb(), None, "docs", client=client)
    assert [d.page_content for d in vs.similarity_search("q", k=1)] == ["old"]
    client.delete_collection("docs")
    client.create_collection("docs").add(ids=["b"], embeddings=[[1.0, 0.0]], documents=["new"])
    # No readiness probe in between: the search itself heals.
    assert [d.page_content for d in vs.similarity_search("q", k=1)] == ["new"]


# --- LLM_PROVIDER=fake ----------------------------------------------------------


def test_fake_llm_answers_and_grades():
    llm = FakeLLM()
    assert llm.invoke("Answer the question") == FakeLLM.ANSWER
    assert llm.invoke("You are a strict grader. ...") == "0.95"


def test_get_llm_fake_provider():
    assert isinstance(get_llm(_settings(llm_provider="fake")), FakeLLM)


@pytest.mark.parametrize("provider", ["gemini", "ollama", "fake"])
def test_every_llm_provider_is_accepted(monkeypatch, provider):
    # The eval gate runs on ollama and the load test on fake: both must coexist.
    monkeypatch.setenv("LLM_PROVIDER", provider)
    assert get_settings().llm_provider == provider


def test_llm_provider_is_validated(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        get_settings()


# --- shared rate limiter ----------------------------------------------------------


def test_build_rate_limiter_without_redis_is_in_process():
    assert isinstance(build_rate_limiter(10, None), RateLimiter)


class _DownRedis:
    def register_script(self, _):
        def run(**_kwargs):
            raise ConnectionError("redis down")

        return run

    def ping(self):
        raise ConnectionError("redis down")


def test_redis_limiter_falls_back_to_local_limits_when_redis_is_down():
    limiter = RedisRateLimiter(2, _DownRedis())
    assert limiter.acquire("k") == 0.0
    assert limiter.acquire("k") == 0.0
    assert limiter.acquire("k") > 0  # still limited, per replica


def test_ready_reports_redis_outage_as_degraded_but_stays_ready(monkeypatch):
    import rag.api as api_mod

    monkeypatch.setattr(api_mod, "build_rate_limiter", lambda *_: RedisRateLimiter(5, _DownRedis()))
    app = create_app(graph=_Graph(), settings=_settings(redis_url="redis://x"))
    with TestClient(app) as c:
        r = c.get("/ready")
        assert r.status_code == 200
        assert r.json() == {"status": "ready", "checks": {"redis": "degraded"}}
        # Requests still work, limited per replica.
        assert c.post("/query", json={"question": "hi"}, headers=AUTH).status_code == 200


@pytest.mark.skipif(not os.getenv("TEST_REDIS_URL"), reason="needs TEST_REDIS_URL (real Redis/Valkey)")
def test_redis_limiter_shares_one_budget_across_replicas():
    url = os.environ["TEST_REDIS_URL"]
    replica_a = build_rate_limiter(3, url)
    replica_b = build_rate_limiter(3, url)
    assert isinstance(replica_a, RedisRateLimiter)
    key = f"test-{uuid.uuid4()}"
    allowed = [replica_a.acquire(key) == 0, replica_b.acquire(key) == 0, replica_a.acquire(key) == 0]
    assert allowed == [True, True, True]
    wait = replica_b.acquire(key)
    assert 0 < wait <= 20.0 + 0.5  # one token refills every 60/3 s
    assert replica_a.ping()


# --- Chroma client and backups ------------------------------------------------------


def test_make_chroma_client_uses_http_when_host_is_set(monkeypatch):
    import chromadb

    seen = {}

    def fake_http_client(**kwargs):
        seen.update(kwargs)
        return "http-client"

    monkeypatch.setattr(chromadb, "HttpClient", fake_http_client)
    s = _settings(chroma_host="chroma", chroma_port=8001, chroma_auth_token="t0k")
    assert make_chroma_client(s) == "http-client"
    assert seen["host"] == "chroma" and seen["port"] == 8001
    assert seen["headers"] == {"Authorization": "Bearer t0k"}


def test_make_chroma_client_embedded_by_default(tmp_path):
    client = make_chroma_client(_settings(chroma_dir=str(tmp_path)))
    client.get_or_create_collection("xyz")
    assert chroma_backup.collection_names(client) == ["xyz"]


def _seed(client, name="docs", n=1200):
    col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    col.upsert(
        ids=[f"id-{i}" for i in range(n)],
        embeddings=[[float(i % 7), 1.0, float(i % 3)] for i in range(n)],
        documents=[f"doc {i}" for i in range(n)],
        metadatas=[{"source": f"s{i % 5}.md"} for i in range(n)],
    )
    return col


def _roundtrip(src, dst, tmp_path):
    _seed(src)
    out = tmp_path / "backup.jsonl.gz"
    assert chroma_backup.export(src, str(out), None) == {"docs": 1200}
    assert chroma_backup.verify(str(out)) == {"docs": 1200}
    assert chroma_backup.restore(dst, str(out), replace=True) == {"docs": 1200}
    restored = dst.get_collection("docs")
    assert restored.count() == 1200
    got = restored.get(ids=["id-1199"], include=["embeddings", "documents", "metadatas"])
    assert got["documents"] == ["doc 1199"]
    assert got["metadatas"] == [{"source": "s4.md"}]
    assert [round(x, 3) for x in list(got["embeddings"][0])] == [2.0, 1.0, 2.0]
    assert (restored.metadata or {}).get("hnsw:space") == "cosine"


def test_backup_restore_roundtrip_embedded(tmp_path):
    import chromadb

    src = chromadb.PersistentClient(path=str(tmp_path / "src"))
    dst = chromadb.PersistentClient(path=str(tmp_path / "dst"))
    _roundtrip(src, dst, tmp_path)


def test_backup_verify_rejects_truncated_file(tmp_path):
    import gzip

    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    _seed(client, n=10)
    out = tmp_path / "b.jsonl.gz"
    chroma_backup.export(client, str(out), None)
    lines = gzip.open(out, "rt").read().splitlines()
    bad = tmp_path / "bad.jsonl.gz"
    with gzip.open(bad, "wt") as fh:
        fh.write("\n".join(lines[:-1]) + "\n")
    with pytest.raises(SystemExit, match="truncated"):
        chroma_backup.verify(str(bad))


@pytest.mark.skipif(not os.getenv("CHROMA_TEST_HOST"), reason="needs CHROMA_TEST_HOST")
def test_backup_restore_roundtrip_against_chroma_server(tmp_path):
    import chromadb

    host = os.environ["CHROMA_TEST_HOST"]
    port = int(os.getenv("CHROMA_TEST_PORT", "8000"))
    server = chromadb.HttpClient(host=host, port=port)
    for name in chroma_backup.collection_names(server):
        server.delete_collection(name)
    dst = chromadb.PersistentClient(path=str(tmp_path / "dst"))
    _roundtrip(server, dst, tmp_path)
    # ...and back into the server.
    server.delete_collection("docs")
    chroma_backup.restore(server, str(tmp_path / "backup.jsonl.gz"), replace=False)
    assert server.get_collection("docs").count() == 1200


def test_build_index_chunk_ids_are_stable():
    from langchain_core.documents import Document

    build_index = _load_script("build_index")
    chunks = [Document(page_content="a", metadata={"source": "x.md"}),
              Document(page_content="b", metadata={"source": "x.md"})]
    assert build_index.chunk_ids(chunks) == build_index.chunk_ids(list(chunks))
    assert len(set(build_index.chunk_ids(chunks))) == 2

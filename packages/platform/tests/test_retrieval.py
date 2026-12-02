"""One behavioural suite for every vector store backend.

pgvector runs when PLATFORM_TEST_PGVECTOR_URL points at a Postgres with the
extension available (CI uses the pgvector/pgvector image); Chroma runs when
chromadb is installed.
"""

import os
import uuid

import pytest

from ragplatform.db import Database
from ragplatform.retrieval import (
    ChromaVectorStore,
    MemoryVectorStore,
    PgVectorStore,
    check_collection,
    copy_store,
    cosine_distance,
)

PG_URL = os.getenv("PLATFORM_TEST_PGVECTOR_URL", "")


def _pg():
    if not PG_URL:
        pytest.skip("PLATFORM_TEST_PGVECTOR_URL not set")
    return PgVectorStore(Database(PG_URL))


def _chroma(collection):
    chromadb = pytest.importorskip("chromadb")
    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection(
        f"t-{uuid.uuid4().hex[:8]}", metadata={"hnsw:space": "cosine"}
    )
    return ChromaVectorStore({collection: col})


@pytest.fixture(params=["memory", "chroma", "pgvector"])
def store_and_collection(request):
    collection = f"test-{uuid.uuid4().hex[:10]}"
    if request.param == "memory":
        return MemoryVectorStore(), collection
    if request.param == "chroma":
        return _chroma(collection), collection
    return _pg(), collection


def _vec(*xs):
    v = [0.0] * 4
    for i, x in enumerate(xs):
        v[i] = x
    return v


def _seed(store, col):
    store.upsert(
        "acme", col,
        ["a1", "a2", "a3"],
        ["alpha one", "alpha two", "beta"],
        [_vec(1, 0), _vec(0.9, 0.1), _vec(0, 1)],
        [
            {"owner": "u1", "filename": "a.pdf", "page": 1},
            {"owner": "u1", "filename": "b.pdf", "page": 2},
            {"owner": "u2", "filename": "a.pdf", "page": 1},
        ],
    )
    store.upsert("globex", col, ["g1"], ["alpha other tenant"], [_vec(1, 0)],
                 [{"owner": "u1", "filename": "a.pdf", "page": 1}])


def test_search_is_tenant_scoped_and_ordered(store_and_collection):
    store, col = store_and_collection
    _seed(store, col)
    hits = store.search("acme", col, _vec(1, 0), k=5)
    assert [h.id for h in hits] == ["a1", "a2", "a3"]
    assert hits[0].distance == pytest.approx(0.0, abs=1e-5)
    assert hits[0].text == "alpha one"
    assert hits[0].metadata["filename"] == "a.pdf"
    assert [h.id for h in store.search("globex", col, _vec(1, 0), k=5)] == ["g1"]
    assert store.search("nobody", col, _vec(1, 0), k=5) == []


def test_search_filters_on_metadata(store_and_collection):
    store, col = store_and_collection
    _seed(store, col)
    hits = store.search("acme", col, _vec(0, 1), k=5, where={"owner": "u1"})
    assert {h.id for h in hits} == {"a1", "a2"}
    both = store.search("acme", col, _vec(1, 0), k=5, where={"owner": "u1", "filename": "b.pdf"})
    assert [h.id for h in both] == ["a2"]
    exact = store.search("acme", col, _vec(1, 0), k=1, where={"owner": "u1"}, exact=True)
    assert [h.id for h in exact] == ["a1"]


def test_get_count_and_cross_tenant_admin_reads(store_and_collection):
    store, col = store_and_collection
    _seed(store, col)
    assert store.count("acme", col) == 3
    assert store.count("acme", col, {"owner": "u1"}) == 2
    assert store.count(None, col) == 4
    got = store.get("acme", col, {"owner": "u2"}, include_embeddings=True)
    assert [(r.id, r.tenant_id) for r in got] == [("a3", "acme")]
    assert got[0].embedding == pytest.approx(_vec(0, 1))
    assert store.get("acme", col, {"owner": "u1"})[0].embedding is None
    assert len(store.get("acme", col, limit=1)) == 1
    tenants = {r.tenant_id for r in store.get(None, col, {"owner": "u1"})}
    assert tenants == {"acme", "globex"}


def test_upsert_replaces_and_delete_is_tenant_scoped(store_and_collection):
    store, col = store_and_collection
    _seed(store, col)
    store.upsert("acme", col, ["a1"], ["alpha one v2"], [_vec(1, 0)],
                 [{"owner": "u1", "filename": "a.pdf", "page": 1}])
    assert store.count("acme", col) == 3
    assert store.get("acme", col, {"filename": "a.pdf", "owner": "u1"})[0].text == "alpha one v2"
    # Deleting u1's a.pdf in acme leaves globex's identical-looking chunk alone.
    assert store.delete("acme", col, {"owner": "u1", "filename": "a.pdf"}) == 1
    assert store.count("globex", col) == 1
    assert store.delete("acme", col, ids=["a2", "missing"]) == 1
    assert store.delete("acme", col, ids=[]) == 0
    assert {r.id for r in store.get("acme", col)} == {"a3"}


def test_unknown_collection_is_empty(store_and_collection):
    store, _ = store_and_collection
    if store.backend == "chroma":
        pytest.skip("Chroma collections are configured up front")
    assert store.search("acme", "never-written", _vec(1), k=3) == []
    assert store.count("acme", "never-written") == 0
    assert store.delete("acme", "never-written") == 0


def test_copy_store_moves_every_tenant_with_embeddings():
    src, dst = MemoryVectorStore(), MemoryVectorStore()
    _seed(src, "docs")
    counts = copy_store(src, dst, "docs", batch_size=2)
    assert counts == {"acme": 3, "globex": 1}
    assert [h.id for h in dst.search("acme", "docs", _vec(1, 0), k=1)] == ["a1"]


def test_copy_from_chroma_keeps_pre_tenant_chunks_in_default_tenant():
    chromadb = pytest.importorskip("chromadb")
    col = chromadb.EphemeralClient().get_or_create_collection(f"t-{uuid.uuid4().hex[:8]}")
    col.add(ids=["old"], embeddings=[_vec(1)], documents=["legacy"], metadatas=[{"owner": "u"}])
    dst = MemoryVectorStore()
    assert copy_store(ChromaVectorStore({"docs": col}), dst, "docs") == {"default": 1}
    assert dst.get("default", "docs")[0].text == "legacy"


def test_validation():
    with pytest.raises(ValueError):
        check_collection("bad name; drop table")
    with pytest.raises(ValueError):
        MemoryVectorStore().upsert("t", "c", ["a"], [], [], [])
    assert cosine_distance([1, 0], [0, 1]) == pytest.approx(1.0)


def test_pgvector_rejects_non_postgres_and_mixed_dimensions():
    with pytest.raises(ValueError, match="PostgreSQL"):
        PgVectorStore(Database("sqlite://"))
    store = _pg()
    col = f"dims-{uuid.uuid4().hex[:8]}"
    store.upsert("t", col, ["a"], ["x"], [[1.0, 0.0]], [{}])
    with pytest.raises(ValueError, match="dimension"):
        store.upsert("t", col, ["b"], ["y"], [[1.0, 0.0, 0.0]], [{}])
    with pytest.raises(ValueError, match="dimensions"):
        store.search("t", col, [1.0, 0.0, 0.0], k=1)


def test_pgvector_filtered_search_returns_k_among_many_neighbours():
    """Many near-identical chunks from other owners must not crowd out one owner's
    results: the filtered index scan keeps going until k rows match."""
    store = _pg()
    col = f"crowd-{uuid.uuid4().hex[:8]}"
    n = 400
    store.upsert(
        "t", col,
        [f"o{i}" for i in range(n)], ["same text"] * n,
        [_vec(1, 0.001 * i) for i in range(n)],
        [{"owner": f"other{i}"} for i in range(n)],
    )
    store.upsert("t", col, ["mine1", "mine2", "mine3"], ["mine"] * 3,
                 [_vec(0.2, 1), _vec(0.3, 1), _vec(0.4, 1)], [{"owner": "me"}] * 3)
    hits = store.search("t", col, _vec(1, 0), k=3, where={"owner": "me"})
    assert sorted(h.id for h in hits) == ["mine1", "mine2", "mine3"]


def test_pgvector_readiness_fails_while_the_table_is_missing():
    store = _pg()
    store.ping()
    from sqlalchemy import text

    with store.db.engine.begin() as conn:
        conn.execute(text("ALTER TABLE rag_chunks RENAME TO rag_chunks_away"))
    try:
        with pytest.raises(Exception, match="rag_chunks"):
            store.ping()
    finally:
        with store.db.engine.begin() as conn:
            conn.execute(text("ALTER TABLE rag_chunks_away RENAME TO rag_chunks"))
    store.ping()

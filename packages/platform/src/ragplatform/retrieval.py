"""Retrieval: tenant-scoped vector storage behind one interface.

Every operation names a tenant, so one client's chunks can never come back in
another client's search. ``where`` is a flat dict of metadata equality filters
(``{"owner": "u_1", "filename": "a.pdf"}``), combined with AND.

Backends:

* ``PgVectorStore``: Postgres with the pgvector extension. High availability comes
  from Postgres itself (streaming replicas, CloudNativePG failover, point-in-time
  backups), which a single Chroma server cannot give. Tenant and metadata filters
  are applied inside the index scan (``hnsw.iterative_scan``), so a filtered search
  still returns k results.
* ``ChromaVectorStore``: an existing Chroma collection, so deployments can move
  across with ``copy_store()`` and switch ``VECTOR_BACKEND`` when ready.
* ``MemoryVectorStore``: exact search in process, for tests and local development.

Distances are cosine distances (0 = same direction, 2 = opposite).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ragplatform.identity import DEFAULT_TENANT

logger = logging.getLogger(__name__)

Metadata = dict[str, Any]

_VALID_COLLECTION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")
# Any number, the same in every replica: the advisory lock for schema changes.
_SCHEMA_LOCK_ID = 7_243_115_002


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    metadata: Metadata
    tenant_id: str = DEFAULT_TENANT
    embedding: list[float] | None = None


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    metadata: Metadata
    distance: float


class VectorStore(Protocol):
    """What the products need from a vector store."""

    backend: str

    def upsert(
        self,
        tenant_id: str,
        collection: str,
        ids: Sequence[str],
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Sequence[Metadata],
    ) -> None: ...

    def search(
        self,
        tenant_id: str,
        collection: str,
        embedding: Sequence[float],
        k: int,
        where: Mapping[str, Any] | None = None,
        *,
        exact: bool = False,
    ) -> list[Hit]: ...

    def get(
        self,
        tenant_id: str | None,
        collection: str,
        where: Mapping[str, Any] | None = None,
        *,
        limit: int | None = None,
        include_embeddings: bool = False,
    ) -> list[Record]: ...

    def count(
        self, tenant_id: str | None, collection: str, where: Mapping[str, Any] | None = None
    ) -> int: ...

    def delete(
        self,
        tenant_id: str,
        collection: str,
        where: Mapping[str, Any] | None = None,
        ids: Sequence[str] | None = None,
    ) -> int: ...

    def ping(self) -> None: ...


def check_collection(name: str) -> str:
    if not _VALID_COLLECTION.match(name):
        raise ValueError(f"Invalid collection name {name!r}")
    return name


def cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return 1.0 - dot / (na * nb)


def _matches(metadata: Mapping[str, Any], where: Mapping[str, Any] | None) -> bool:
    return all(metadata.get(k) == v for k, v in (where or {}).items())


def _check_lengths(ids, texts, embeddings, metadatas) -> None:
    if not (len(ids) == len(texts) == len(embeddings) == len(metadatas)):
        raise ValueError("ids, texts, embeddings and metadatas must have the same length")


# --- in memory ------------------------------------------------------------------------


@dataclass
class MemoryVectorStore:
    """Exact cosine search over a dict. Tests and local development only."""

    backend: str = "memory"
    _rows: dict[tuple[str, str, str], Record] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def upsert(self, tenant_id, collection, ids, texts, embeddings, metadatas) -> None:
        _check_lengths(ids, texts, embeddings, metadatas)
        with self._lock:
            for i, t, e, m in zip(ids, texts, embeddings, metadatas, strict=True):
                self._rows[(tenant_id, collection, i)] = Record(
                    i, t, dict(m), tenant_id, [float(x) for x in e]
                )

    def _select(self, tenant_id, collection, where) -> list[Record]:
        with self._lock:
            rows = list(self._rows.items())
        return [
            r
            for (t, c, _), r in rows
            if c == collection and (tenant_id is None or t == tenant_id)
            and _matches(r.metadata, where)
        ]

    def search(self, tenant_id, collection, embedding, k, where=None, *, exact=False):
        hits = [
            Hit(r.id, r.text, r.metadata, cosine_distance(embedding, r.embedding or []))
            for r in self._select(tenant_id, collection, where)
        ]
        return sorted(hits, key=lambda h: h.distance)[:k]

    def get(self, tenant_id, collection, where=None, *, limit=None, include_embeddings=False):
        rows = self._select(tenant_id, collection, where)
        if not include_embeddings:
            rows = [Record(r.id, r.text, r.metadata, r.tenant_id) for r in rows]
        return rows[:limit] if limit is not None else rows

    def count(self, tenant_id, collection, where=None) -> int:
        return len(self._select(tenant_id, collection, where))

    def delete(self, tenant_id, collection, where=None, ids=None) -> int:
        wanted = set(ids) if ids is not None else None
        with self._lock:
            keys = [
                key
                for key, r in self._rows.items()
                if key[0] == tenant_id and key[1] == collection
                and (wanted is None or r.id in wanted)
                and _matches(r.metadata, where)
            ]
            for key in keys:
                del self._rows[key]
        return len(keys)

    def ping(self) -> None:
        return None


# --- Chroma ---------------------------------------------------------------------------


def _chroma_where(where: Mapping[str, Any] | None) -> Any:
    items = [{k: v} for k, v in (where or {}).items()]
    if not items:
        return None
    return items[0] if len(items) == 1 else {"$and": items}


class ChromaVectorStore:
    """Adapter for Chroma collections. ``collections`` maps a collection name to a
    Chroma collection object (or a callable returning one).

    The tenant lives in each chunk's ``tenant`` metadata. Chunks written before
    tenants existed have none and belong to the default tenant; Chroma cannot
    filter on a missing key, so default-tenant reads filter in Python.
    """

    backend = "chroma"

    def __init__(self, collections: Mapping[str, Any]):
        self._collections = dict(collections)

    def _col(self, name: str) -> Any:
        try:
            col = self._collections[name]
        except KeyError:
            raise ValueError(f"Unknown collection {name!r}") from None
        return col() if callable(col) and not hasattr(col, "query") else col

    @staticmethod
    def _tenant_of(meta: Mapping[str, Any] | None) -> str:
        return str((meta or {}).get("tenant") or DEFAULT_TENANT)

    @staticmethod
    def _scoped(tenant_id: str | None, where: Mapping[str, Any] | None) -> dict[str, Any]:
        scoped = dict(where or {})
        if tenant_id is not None and tenant_id != DEFAULT_TENANT:
            scoped["tenant"] = tenant_id
        return scoped

    def upsert(self, tenant_id, collection, ids, texts, embeddings, metadatas) -> None:
        _check_lengths(ids, texts, embeddings, metadatas)
        if not ids:
            return
        metas = [{**m, "tenant": tenant_id} for m in metadatas]
        self._col(collection).upsert(
            ids=list(ids),
            embeddings=[list(e) for e in embeddings],
            documents=list(texts),
            metadatas=metas,
        )

    def search(self, tenant_id, collection, embedding, k, where=None, *, exact=False):
        col = self._col(collection)
        scoped = self._scoped(tenant_id, where)
        if exact:
            records = self.get(tenant_id, collection, where, include_embeddings=True)
            hits = [
                Hit(r.id, r.text, r.metadata, cosine_distance(embedding, r.embedding or []))
                for r in records
            ]
            return sorted(hits, key=lambda h: h.distance)[:k]
        res = col.query(
            query_embeddings=[list(embedding)], n_results=k, where=_chroma_where(scoped)
        )
        ids = res["ids"][0]
        metas = (res.get("metadatas") or [[]])[0] or []
        docs = (res.get("documents") or [[]])[0] or []
        dists = (res.get("distances") or [[]])[0] or []
        hits = []
        for i, chunk_id in enumerate(ids):
            meta = dict(metas[i] or {}) if i < len(metas) else {}
            if self._tenant_of(meta) != tenant_id:
                continue
            hits.append(
                Hit(
                    chunk_id,
                    docs[i] if i < len(docs) else "",
                    meta,
                    float(dists[i]) if i < len(dists) else 0.0,
                )
            )
        return hits

    def get(self, tenant_id, collection, where=None, *, limit=None, include_embeddings=False):
        include = ["metadatas", "documents"] + (["embeddings"] if include_embeddings else [])
        kwargs: dict[str, Any] = {"where": _chroma_where(self._scoped(tenant_id, where))}
        # The default tenant is filtered in Python, so the limit applies after that.
        if limit is not None and tenant_id != DEFAULT_TENANT:
            kwargs["limit"] = limit
        got = self._col(collection).get(include=include, **kwargs)
        metas = got.get("metadatas") or []
        docs = got.get("documents") or []
        embs = got.get("embeddings")
        out: list[Record] = []
        for i, chunk_id in enumerate(got["ids"]):
            meta = dict(metas[i] or {}) if i < len(metas) else {}
            owner_tenant = self._tenant_of(meta)
            if tenant_id is not None and owner_tenant != tenant_id:
                continue
            emb = None
            if include_embeddings and embs is not None and i < len(embs):
                emb = [float(x) for x in embs[i]]
            out.append(Record(chunk_id, docs[i] if i < len(docs) else "", meta, owner_tenant, emb))
            if limit is not None and len(out) >= limit:
                break
        return out

    def count(self, tenant_id, collection, where=None) -> int:
        if tenant_id is None and not where:
            return int(self._col(collection).count())
        return len(self.get(tenant_id, collection, where))

    def delete(self, tenant_id, collection, where=None, ids=None) -> int:
        records = self.get(tenant_id, collection, where)
        doomed = [r.id for r in records if ids is None or r.id in set(ids)]
        if doomed:
            self._col(collection).delete(ids=doomed)
        return len(doomed)

    def ping(self) -> None:
        for name in self._collections:
            self._col(name).count()


# --- Postgres + pgvector --------------------------------------------------------------


def _vector_literal(embedding: Iterable[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"


class PgVectorStore:
    """Chunks in one Postgres table, one partial HNSW index per collection.

    The table and the indexes are created on first use (``ensure_schema``), under
    an advisory lock so replicas starting together take turns. Each collection has
    a fixed embedding dimension, stored with its index; mixing models in one
    collection is refused.
    """

    backend = "pgvector"

    def __init__(self, db: Any, *, ef_search: int = 100):
        if db.dialect != "postgresql":
            raise ValueError("PgVectorStore needs a PostgreSQL DATABASE_URL with pgvector")
        self.db = db
        self.ef_search = ef_search
        self._dims: dict[str, int] = {}
        self._schema_ready = False
        self._lock = threading.Lock()

    # schema ---------------------------------------------------------------------------

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        from sqlalchemy import text

        with self._lock, self.db.engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": _SCHEMA_LOCK_ID})
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS rag_collections (
                        name text PRIMARY KEY,
                        dim integer NOT NULL CHECK (dim > 0),
                        created_at timestamptz NOT NULL DEFAULT now()
                    )"""
                )
            )
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS rag_chunks (
                        tenant_id text NOT NULL,
                        collection text NOT NULL REFERENCES rag_collections(name),
                        id text NOT NULL,
                        text text NOT NULL,
                        metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
                        embedding vector NOT NULL,
                        updated_at timestamptz NOT NULL DEFAULT now(),
                        PRIMARY KEY (collection, tenant_id, id)
                    )"""
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS rag_chunks_metadata "
                    "ON rag_chunks USING gin (metadata jsonb_path_ops)"
                )
            )
        self._schema_ready = True

    def _index_name(self, collection: str) -> str:
        return "rag_chunks_hnsw_" + hashlib.sha256(collection.encode()).hexdigest()[:16]

    def ensure_collection(self, collection: str, dim: int) -> int:
        """Register ``collection`` with embedding size ``dim`` and build its index."""
        check_collection(collection)
        if dim <= 0:
            raise ValueError("dim must be positive")
        known = self._dim(collection)
        if known is not None:
            if known != dim:
                raise ValueError(
                    f"Collection {collection!r} holds {known}-dimension embeddings, got {dim}. "
                    "Use one collection per embedding model."
                )
            return known
        self.ensure_schema()
        from sqlalchemy import text

        with self.db.engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": _SCHEMA_LOCK_ID})
            conn.execute(
                text(
                    "INSERT INTO rag_collections (name, dim) VALUES (:n, :d) "
                    "ON CONFLICT (name) DO NOTHING"
                ),
                {"n": collection, "d": dim},
            )
            stored = conn.execute(
                text("SELECT dim FROM rag_collections WHERE name = :n"), {"n": collection}
            ).scalar_one()
            if stored != dim:
                raise ValueError(f"Collection {collection!r} holds {stored}-dimension embeddings")
            # The collection name is validated above, so it is safe in DDL.
            conn.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS {self._index_name(collection)} ON rag_chunks "
                    f"USING hnsw ((embedding::vector({dim})) vector_cosine_ops) "
                    f"WHERE collection = '{collection}'"
                )
            )
        self._dims[collection] = dim
        return dim

    def _dim(self, collection: str) -> int | None:
        """The collection's embedding size, or None if nothing was written to it."""
        if collection in self._dims:
            return self._dims[collection]
        self.ensure_schema()
        from sqlalchemy import text

        with self.db.engine.connect() as conn:
            dim = conn.execute(
                text("SELECT dim FROM rag_collections WHERE name = :n"), {"n": collection}
            ).scalar()
        if dim is None:
            return None
        self._dims[collection] = int(dim)
        return int(dim)

    # filters --------------------------------------------------------------------------

    @staticmethod
    def _filters(
        tenant_id: str | None, collection: str, where: Mapping[str, Any] | None
    ) -> tuple[str, dict[str, Any]]:
        clauses = ["collection = :collection"]
        params: dict[str, Any] = {"collection": collection}
        if tenant_id is not None:
            clauses.append("tenant_id = :tenant")
            params["tenant"] = tenant_id
        if where:
            clauses.append("metadata @> CAST(:where AS jsonb)")
            params["where"] = json.dumps(dict(where))
        return " AND ".join(clauses), params

    # operations -----------------------------------------------------------------------

    def upsert(self, tenant_id, collection, ids, texts, embeddings, metadatas) -> None:
        _check_lengths(ids, texts, embeddings, metadatas)
        if not ids:
            return
        dim = self.ensure_collection(collection, len(embeddings[0]))
        from sqlalchemy import text

        rows = []
        for i, t, e, m in zip(ids, texts, embeddings, metadatas, strict=True):
            if len(e) != dim:
                raise ValueError(f"Embedding for {i!r} has {len(e)} dimensions, expected {dim}")
            rows.append(
                {
                    "tenant": tenant_id,
                    "collection": collection,
                    "id": i,
                    "text": t,
                    "metadata": json.dumps(dict(m)),
                    "embedding": _vector_literal(e),
                }
            )
        with self.db.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO rag_chunks (tenant_id, collection, id, text, metadata, embedding)
                    VALUES (:tenant, :collection, :id, :text,
                            CAST(:metadata AS jsonb), CAST(:embedding AS vector))
                    ON CONFLICT (collection, tenant_id, id) DO UPDATE SET
                        text = EXCLUDED.text,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding,
                        updated_at = now()"""
                ),
                rows,
            )

    def search(self, tenant_id, collection, embedding, k, where=None, *, exact=False):
        dim = self._dim(collection)
        if dim is None or k <= 0:
            return []
        if len(embedding) != dim:
            raise ValueError(f"Query has {len(embedding)} dimensions, collection has {dim}")
        from sqlalchemy import text

        cond, params = self._filters(tenant_id, collection, where)
        params.update(q=_vector_literal(embedding), k=k)
        distance = f"(embedding::vector({dim}) <=> CAST(:q AS vector({dim})))"
        sql = text(
            f"SELECT id, text, metadata, {distance} AS distance FROM rag_chunks "
            f"WHERE {cond} ORDER BY {distance} LIMIT :k"
        )
        with self.db.engine.begin() as conn:
            if exact:
                conn.execute(text("SET LOCAL enable_indexscan = off"))
            else:
                conn.execute(text(f"SET LOCAL hnsw.ef_search = {int(self.ef_search)}"))
                # pgvector >= 0.8: keep scanning the index until k rows pass the
                # filters, so a tenant's or owner's results are never cut short.
                try:
                    with conn.begin_nested():
                        conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
                except Exception:  # noqa: BLE001 - older pgvector
                    logger.debug("hnsw.iterative_scan unavailable", exc_info=True)
            rows = conn.execute(sql, params).all()
        hits = [Hit(r.id, r.text, dict(r.metadata), float(r.distance)) for r in rows]
        # relaxed_order may return rows slightly out of order.
        return sorted(hits, key=lambda h: h.distance)

    def get(self, tenant_id, collection, where=None, *, limit=None, include_embeddings=False):
        if self._dim(collection) is None:
            return []
        from sqlalchemy import text

        cond, params = self._filters(tenant_id, collection, where)
        cols = "id, text, metadata, tenant_id"
        if include_embeddings:
            cols += ", embedding::text AS emb"
        sql = f"SELECT {cols} FROM rag_chunks WHERE {cond} ORDER BY tenant_id, id"
        if limit is not None:
            sql += " LIMIT :limit"
            params["limit"] = int(limit)
        with self.db.engine.connect() as conn:
            rows = conn.execute(text(sql), params).all()
        return [
            Record(
                r.id,
                r.text,
                dict(r.metadata),
                r.tenant_id,
                json.loads(r.emb) if include_embeddings else None,
            )
            for r in rows
        ]

    def count(self, tenant_id, collection, where=None) -> int:
        if self._dim(collection) is None:
            return 0
        from sqlalchemy import text

        cond, params = self._filters(tenant_id, collection, where)
        with self.db.engine.connect() as conn:
            return int(
                conn.execute(text(f"SELECT count(*) FROM rag_chunks WHERE {cond}"), params).scalar()
                or 0
            )

    def delete(self, tenant_id, collection, where=None, ids=None) -> int:
        if self._dim(collection) is None:
            return 0
        from sqlalchemy import bindparam, text

        cond, params = self._filters(tenant_id, collection, where)
        sql = f"DELETE FROM rag_chunks WHERE {cond}"
        stmt = text(sql)
        if ids is not None:
            if not ids:
                return 0
            stmt = text(sql + " AND id IN :ids").bindparams(bindparam("ids", expanding=True))
            params["ids"] = list(ids)
        with self.db.engine.begin() as conn:
            return int(conn.execute(stmt, params).rowcount or 0)

    def ping(self) -> None:
        """Readiness: Postgres answers and the chunks table is there. A dropped or
        not-yet-restored table fails the check rather than being re-created empty."""
        from sqlalchemy import text

        self.ensure_schema()
        with self.db.engine.connect() as conn:
            conn.execute(text("SELECT 1 FROM rag_chunks LIMIT 1")).all()


# --- moving data between stores -------------------------------------------------------


def iter_batches(records: Sequence[Record], size: int) -> Iterator[Sequence[Record]]:
    for start in range(0, len(records), size):
        yield records[start : start + size]


def copy_store(
    src: VectorStore,
    dst: VectorStore,
    collection: str,
    *,
    dst_collection: str | None = None,
    batch_size: int = 500,
) -> dict[str, int]:
    """Copy every chunk of ``collection`` (all tenants) from ``src`` to ``dst``,
    embeddings included, so nothing is re-embedded. Safe to run again: rows are
    upserted. Returns chunk counts per tenant."""
    target = dst_collection or collection
    records = src.get(None, collection, include_embeddings=True)
    by_tenant: dict[str, list[Record]] = {}
    for r in records:
        by_tenant.setdefault(r.tenant_id, []).append(r)
    counts: dict[str, int] = {}
    for tenant, rows in by_tenant.items():
        for batch in iter_batches(rows, batch_size):
            dst.upsert(
                tenant,
                target,
                [r.id for r in batch],
                [r.text for r in batch],
                [r.embedding or [] for r in batch],
                [r.metadata for r in batch],
            )
        counts[tenant] = len(rows)
    return counts


__all__ = [
    "ChromaVectorStore",
    "Hit",
    "MemoryVectorStore",
    "PgVectorStore",
    "Record",
    "VectorStore",
    "check_collection",
    "copy_store",
    "cosine_distance",
]

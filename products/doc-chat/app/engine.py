"""Process-wide singletons: vector store, embedder and RAG engine.

The vector store is Chroma (``VECTOR_BACKEND=chroma``, the default) or Postgres
with pgvector (``VECTOR_BACKEND=pgvector``), both behind
``ragplatform.retrieval.VectorStore``.

Import the module (``import app.engine as engine``) and read attributes at call
time. ``from app.engine import rag_engine`` copies the value at import time,
which is ``None`` until :func:`init` has run.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings
from ragplatform.db import Database
from ragplatform.retrieval import ChromaVectorStore, PgVectorStore, VectorStore

from app.config import settings
from app.rag import RAGEngine

logger = logging.getLogger(__name__)

collection = None  # the Chroma collection (VECTOR_BACKEND=chroma only)
store: VectorStore | None = None
embedder = None
rag_engine: RAGEngine | None = None
chroma_client = None
model_ready = threading.Event()
# How long startup waits for a shared Chroma server or Postgres before giving up.
CHROMA_STARTUP_WAIT_S = 120.0

_init_lock = threading.Lock()


class HashEmbedder:
    """Deterministic character-trigram hashing embedder.

    It needs no model download, which makes it useful for tests and offline
    development. It is not a semantic model: use it only with EMBED_MODEL=hash.
    """

    name = "hash"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def encode(self, texts, **kwargs):
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for i in range(max(len(text) - 2, 0)):
                h = hashlib.md5(text[i : i + 3].encode()).digest()
                for j in range(4):
                    out[row, (h[j] * 4 + j) % self.dim] += 1.0
            norm = np.linalg.norm(out[row])
            if norm > 0:
                out[row] /= norm
        return out[0] if single else out


class SentenceTransformerEmbedder:
    """Thin wrapper around sentence-transformers with normalised output."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts, **kwargs):
        kwargs.setdefault("show_progress_bar", False)
        kwargs.setdefault("normalize_embeddings", True)
        return self._model.encode(texts, **kwargs)


def build_embedder(model_name: str):
    if model_name == "hash":
        logger.warning("Using the hash embedder: retrieval quality is not semantic.")
        return HashEmbedder()
    return SentenceTransformerEmbedder(model_name)


def collection_name_for(model_name: str) -> str:
    """One collection per embedding model, so vectors from different models never mix."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", model_name.split("/")[-1]).strip("-").lower()
    return f"docchat-{slug}"[:63]


def make_chroma_client():
    """HTTP client for a shared Chroma server when CHROMA_HOST is set, else the
    embedded on-disk store at CHROMA_PATH (usable by one process only)."""
    chroma_settings = ChromaSettings(anonymized_telemetry=False)
    if settings.chroma_host:
        headers = None
        if settings.chroma_auth_token:
            headers = {"Authorization": f"Bearer {settings.chroma_auth_token}"}
        return chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            ssl=settings.chroma_ssl,
            headers=headers,
            settings=chroma_settings,
        )
    return chromadb.PersistentClient(path=settings.chroma_path, settings=chroma_settings)


class SelfHealingCollection:
    """A Chroma collection handle that survives the collection being re-created.

    Restoring a backup with --replace (or re-creating the collection by hand) gives it
    a new id, and Chroma rejects calls made with the old one. Every method call that
    fails is retried once against the collection looked up again by name; if the
    collection really is gone, the second error propagates.
    """

    def __init__(self, client, name: str, metadata: dict | None = None):
        self._client = client
        self._name = name
        self._metadata = metadata
        self._inner = client.get_or_create_collection(name=name, metadata=metadata)

    @property
    def name(self) -> str:
        return self._name

    def refresh(self) -> None:
        self._inner = self._client.get_collection(self._name)

    def __getattr__(self, attr):
        target = getattr(self._inner, attr)
        if not callable(target):
            return target

        def call(*args, **kwargs):
            try:
                return getattr(self._inner, attr)(*args, **kwargs)
            except Exception:  # noqa: BLE001
                try:
                    self.refresh()
                except Exception:  # noqa: BLE001
                    pass  # not re-created (yet): retry below raises the real error
                return getattr(self._inner, attr)(*args, **kwargs)

        return call


def check_vector_store() -> None:
    """Readiness: the vector store answers (and the Chroma collection exists)."""
    if store is None:
        raise RuntimeError("engine not initialised")
    if collection is not None:
        collection.count()
    else:
        store.ping()


def _connect_chroma(name: str) -> VectorStore:
    global chroma_client, collection
    chroma_client = make_chroma_client()
    collection = SelfHealingCollection(
        chroma_client, name, metadata={"hnsw:space": "cosine", "embed_model": settings.embed_model}
    )
    return ChromaVectorStore({name: collection})


def _connect_pgvector(name: str, dim: int) -> VectorStore:
    url = settings.vector_database_url or settings.database_url
    if not url:
        raise RuntimeError("VECTOR_BACKEND=pgvector needs VECTOR_DATABASE_URL or DATABASE_URL")
    pg = PgVectorStore(Database(url))
    pg.ensure_collection(name, dim)
    return pg


def init() -> None:
    global collection, chroma_client, embedder, rag_engine, store
    with _init_lock:
        if model_ready.is_set():
            return
        embedder = build_embedder(settings.embed_model)
        name = collection_name_for(settings.embed_model)
        remote = settings.vector_backend == "pgvector" or bool(settings.chroma_host)
        # A shared Chroma server or Postgres may still be starting (all pods start
        # together on a fresh deploy): wait for it rather than crash-looping.
        deadline = time.monotonic() + CHROMA_STARTUP_WAIT_S
        while True:
            try:
                if settings.vector_backend == "pgvector":
                    dim = len(embedder.encode("dimension probe"))
                    store = _connect_pgvector(name, dim)
                else:
                    store = _connect_chroma(name)
                break
            except Exception as exc:  # noqa: BLE001
                if not remote or time.monotonic() > deadline:
                    raise
                logger.warning("Vector store (%s) not reachable yet (%s); retrying",
                               settings.vector_backend, exc)
                time.sleep(3)
        rag_engine = RAGEngine(store, embedder, name)
        model_ready.set()
        logger.info("DocChat engine ready (embed_model=%s, vector_backend=%s)",
                    settings.embed_model, settings.vector_backend)


def cleanup() -> None:
    global collection, chroma_client, embedder, rag_engine, store
    with _init_lock:
        model_ready.clear()
        rag_engine = None
        collection = None
        store = None
        embedder = None
        chroma_client = None

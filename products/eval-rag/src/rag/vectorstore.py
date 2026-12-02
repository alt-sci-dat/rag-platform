from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from ragplatform.identity import DEFAULT_TENANT


def get_embeddings(model_name: str):
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


class SelfHealingChroma(Chroma):
    """Chroma vector store that survives its collection being re-created.

    Re-seeding or restoring a backup with --replace gives the collection a new id;
    calls with the old id fail. A failed search looks the collection up again by
    name and retries once, so every replica recovers on its next request.
    """

    def refresh_collection(self) -> None:
        self._chroma_collection = self._client.get_collection(name=self._collection_name)

    def similarity_search(self, *args, **kwargs):
        try:
            return super().similarity_search(*args, **kwargs)
        except Exception:  # noqa: BLE001
            try:
                self.refresh_collection()
            except Exception:  # noqa: BLE001
                pass  # still missing: the retry raises the real error
            return super().similarity_search(*args, **kwargs)


def make_chroma_client(settings):
    """A Chroma client for the configured store.

    With CHROMA_HOST set this is an HTTP client for a shared Chroma server, which is
    what lets several API replicas serve the same index. Otherwise it is the embedded
    on-disk store at CHROMA_DIR (one process per directory).
    """
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    chroma_settings = ChromaSettings(anonymized_telemetry=False)
    if settings.chroma_host:
        headers = {}
        if settings.chroma_auth_token:
            headers["Authorization"] = f"Bearer {settings.chroma_auth_token}"
        return chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            ssl=settings.chroma_ssl,
            headers=headers or None,
            settings=chroma_settings,
        )
    return chromadb.PersistentClient(path=settings.chroma_dir, settings=chroma_settings)


def build_vectorstore(
    chunks: list[Document],
    embeddings,
    persist_dir: str | None,
    collection_name: str,
    client=None,
    ids: list[str] | None = None,
) -> Chroma:
    if client is not None:
        return Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            client=client,
            collection_name=collection_name,
            ids=ids,
        )
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
        ids=ids,
    )


def load_vectorstore(
    embeddings, persist_dir: str | None, collection_name: str, client=None
) -> Chroma:
    if client is not None:
        return SelfHealingChroma(
            embedding_function=embeddings,
            client=client,
            collection_name=collection_name,
        )
    return Chroma(
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )


def retrieve(vs: Chroma, query: str, k: int) -> list[Document]:
    return vs.similarity_search(query, k=k)


class PlatformVectorStore:
    """The graph's ``similarity_search`` over a shared ``ragplatform.retrieval``
    store (VECTOR_BACKEND=pgvector). The eval corpus is one shared knowledge base,
    so it lives in the default tenant."""

    def __init__(self, store: Any, embeddings: Any, collection: str,
                 tenant_id: str = DEFAULT_TENANT):
        self.store = store
        self.embeddings = embeddings
        self.collection = collection
        self.tenant_id = tenant_id

    def similarity_search(self, query: str, k: int = 4, **_: Any) -> list[Document]:
        emb = self.embeddings.embed_query(query)
        hits = self.store.search(self.tenant_id, self.collection, emb, k)
        return [Document(page_content=h.text, metadata=h.metadata) for h in hits]

    def count(self) -> int:
        return int(self.store.count(self.tenant_id, self.collection))

    def ids(self) -> set[str]:
        return {r.id for r in self.store.get(self.tenant_id, self.collection)}

    def upsert(self, chunks: list[Document], ids: list[str]) -> None:
        texts = [c.page_content for c in chunks]
        vectors = self.embeddings.embed_documents(texts)
        self.store.upsert(self.tenant_id, self.collection, ids, texts, vectors,
                          [dict(c.metadata) for c in chunks])

    def delete(self, ids: list[str]) -> int:
        return int(self.store.delete(self.tenant_id, self.collection, ids=ids))


def make_pgvector_store(settings, embeddings) -> PlatformVectorStore:
    from ragplatform.db import Database
    from ragplatform.retrieval import PgVectorStore

    if not settings.vector_database_url:
        raise ValueError("VECTOR_BACKEND=pgvector needs VECTOR_DATABASE_URL or DATABASE_URL")
    pg = PgVectorStore(Database(settings.vector_database_url))
    pg.ensure_collection(settings.collection_name, len(embeddings.embed_query("dimension probe")))
    return PlatformVectorStore(pg, embeddings, settings.collection_name)


def open_vectorstore(settings, embeddings) -> Any:
    """The configured store for serving and evaluation."""
    if settings.vector_backend == "pgvector":
        return make_pgvector_store(settings, embeddings)
    client = make_chroma_client(settings) if settings.chroma_host else None
    return load_vectorstore(embeddings, settings.chroma_dir, settings.collection_name,
                            client=client)

"""Build the vector index from docs/corpus.

Writes to Postgres + pgvector with VECTOR_BACKEND=pgvector; otherwise to the
embedded Chroma store at CHROMA_DIR, or, when CHROMA_HOST is set, to the shared
Chroma server. Chunk ids are derived from the content, and chunks that are
no longer in the corpus are removed, so re-running it against a live server is
safe: replicas never see an empty or duplicated index.
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag.config import get_settings
from rag.ingest import chunk_documents, load_documents
from rag.vectorstore import (
    build_vectorstore,
    get_embeddings,
    make_chroma_client,
    make_pgvector_store,
)


def chunk_ids(chunks) -> list[str]:
    ids = []
    for i, c in enumerate(chunks):
        key = f"{c.metadata.get('source', '')}\x00{i}\x00{c.page_content}"
        ids.append(hashlib.sha256(key.encode()).hexdigest()[:32])
    return ids


def main() -> None:
    s = get_settings()
    docs = load_documents("docs/corpus")
    chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
    ids = chunk_ids(chunks)
    emb = get_embeddings(s.embedding_model)
    if s.vector_backend == "pgvector":
        vs = make_pgvector_store(s, emb)
        before = vs.ids()
        vs.upsert(chunks, ids)
        stale = sorted(before - set(ids))
        if stale:
            vs.delete(stale)
        print(f"Indexed {len(chunks)} chunks into pgvector (removed {len(stale)} stale)")
        return
    client = make_chroma_client(s)
    collection = client.get_or_create_collection(s.collection_name)
    before = set(collection.get(include=[])["ids"])
    # Upsert first, then drop stale chunks, so the index is never empty mid-rebuild.
    build_vectorstore(chunks, emb, None, s.collection_name, client=client, ids=ids)
    stale = sorted(before - set(ids))
    if stale:
        collection.delete(ids=stale)
    target = f"{s.chroma_host}:{s.chroma_port}" if s.chroma_host else s.chroma_dir
    print(f"Indexed {len(chunks)} chunks into {target} (removed {len(stale)} stale)")


if __name__ == "__main__":
    main()

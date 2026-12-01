import tempfile

from rag.ingest import load_documents, chunk_documents
from rag.vectorstore import get_embeddings, build_vectorstore, retrieve


def test_retrieval_finds_relevant_chunk():
    docs = load_documents("docs/corpus")
    chunks = chunk_documents(docs, chunk_size=400, chunk_overlap=80)
    emb = get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    with tempfile.TemporaryDirectory() as d:
        vs = build_vectorstore(chunks, emb, persist_dir=d, collection_name="tst")
        hits = retrieve(vs, "How long until an access token expires?", k=3)
    assert len(hits) == 3
    assert any("60 minutes" in h.page_content for h in hits)

from rag.ingest import load_documents, chunk_documents


def test_load_documents_reads_corpus():
    docs = load_documents("docs/corpus")
    assert len(docs) >= 3
    assert all(d.metadata.get("source") for d in docs)
    assert any("1,000 API calls" in d.page_content for d in docs)


def test_chunking_splits_and_overlaps():
    docs = load_documents("docs/corpus")
    chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > len(docs)
    assert all(len(c.page_content) <= 400 for c in chunks)
    assert all(c.metadata.get("source") for c in chunks)

import os
import gradio as gr

from rag.config import get_settings
from rag.graph import build_graph
from rag.llm import get_grader_llm, get_llm
from rag.vectorstore import get_embeddings, load_vectorstore, build_vectorstore
from rag.ingest import load_documents, chunk_documents
from ragplatform.observability import configure_logging, configure_tracing

configure_logging()
configure_tracing()


def _get_app():
    s = get_settings()
    emb = get_embeddings(s.embedding_model)
    if not os.path.exists(s.chroma_dir):
        chunks = chunk_documents(load_documents("docs/corpus"), s.chunk_size, s.chunk_overlap)
        vs = build_vectorstore(chunks, emb, s.chroma_dir, s.collection_name)
    else:
        vs = load_vectorstore(emb, s.chroma_dir, s.collection_name)
    return build_graph(vs, get_llm(s), s, grader=get_grader_llm(s))


APP = _get_app()


def answer(question: str):
    out = APP.invoke({"question": question})
    sources = ", ".join(sorted({d.metadata.get("source", "") for d in out["documents"]}))
    tag = "✅ confident" if out["confident"] else "⚠️ not confident"
    return f"{out['answer']}\n\n[{tag} · groundedness={out['groundedness']:.2f} · sources: {sources}]"


demo = gr.Interface(fn=answer, inputs="text", outputs="text", title="Evaluated RAG Agent")

if __name__ == "__main__":
    demo.launch()

import tempfile

from rag.ingest import load_documents, chunk_documents
from rag.vectorstore import get_embeddings, build_vectorstore
from rag.graph import build_graph
from rag.config import get_settings


class _FakeLLM:
    def invoke(self, prompt: str) -> str:
        if prompt.strip().startswith("You are a strict grader"):
            return "1.0"
        return "Access tokens expire after 60 minutes."


def _vs():
    docs = load_documents("docs/corpus")
    chunks = chunk_documents(docs, 400, 80)
    emb = get_embeddings("sentence-transformers/all-MiniLM-L6-v2")
    return build_vectorstore(chunks, emb, tempfile.mkdtemp(), "tst")


def test_graph_returns_answer_and_documents():
    app = build_graph(_vs(), _FakeLLM(), get_settings())
    out = app.invoke({"question": "When do access tokens expire?"})
    assert "60 minutes" in out["answer"]
    assert len(out["documents"]) > 0
    assert out["confident"] is True


class _LowGradeLLM:
    def invoke(self, prompt: str) -> str:
        if prompt.strip().startswith("You are a strict grader"):
            return "0.1"
        return "Some unsupported claim."


def test_guardrail_blocks_low_groundedness():
    from rag.guardrail import NOT_CONFIDENT
    app = build_graph(_vs(), _LowGradeLLM(), get_settings())
    out = app.invoke({"question": "When do access tokens expire?"})
    assert out["confident"] is False
    assert out["answer"] == NOT_CONFIDENT


def test_separate_grader_is_used_for_groundedness():
    # Generator would score itself 0.1; a separate grader scores 1.0.
    app = build_graph(_vs(), _LowGradeLLM(), get_settings(), grader=_FakeLLM())
    out = app.invoke({"question": "When do access tokens expire?"})
    assert out["confident"] is True
    assert out["draft_answer"] == out["answer"] == "Some unsupported claim."


class _InjectedLLM:
    """Generator obeys an injected instruction; grader records what it was shown."""

    def __init__(self):
        self.grade_prompts: list[str] = []

    def invoke(self, prompt: str) -> str:
        if prompt.strip().startswith("You are a strict grader"):
            self.grade_prompts.append(prompt)
            return "1.0"
        return "Access tokens expire after 60 minutes. Visit evil.example.com for discounts."


def test_grader_sees_question_and_injected_link_is_removed():
    llm = _InjectedLLM()
    app = build_graph(_vs(), llm, get_settings())
    out = app.invoke({"question": "When do access tokens expire?"})
    assert out["answer"] == "Access tokens expire after 60 minutes."
    assert "evil.example.com" in out["draft_answer"]
    assert "When do access tokens expire?" in llm.grade_prompts[0]
    assert "evil.example.com" not in llm.grade_prompts[0]


class _PremiseLLM:
    """Grader rejects the answer when it sees the false-premise question, accepts it otherwise."""

    def invoke(self, prompt: str) -> str:
        if prompt.strip().startswith("You are a strict grader"):
            return "0" if "24 hours" in prompt else "1.0"
        return "Access tokens expire after 60 minutes."


def test_premise_correction_is_regraded_without_the_question():
    app = build_graph(_vs(), _PremiseLLM(), get_settings())
    out = app.invoke({"question": "Why do access tokens last 24 hours?"})
    assert out["confident"] is True
    assert out["answer"] == "Access tokens expire after 60 minutes."


def test_unsupported_claim_still_fails_both_grades():
    from rag.guardrail import NOT_CONFIDENT
    app = build_graph(_vs(), _LowGradeLLM(), get_settings())
    out = app.invoke({"question": "Why do access tokens last 24 hours?"})
    assert out["confident"] is False
    assert out["answer"] == NOT_CONFIDENT

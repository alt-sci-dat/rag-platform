"""Guards the RAGAS eval pipeline.

These tests deliberately import `ragas` and exercise the deterministic dataset
builder WITHOUT calling any real LLM. They exist because the eval pipeline is
the project's headline feature: a dependency break that stops `ragas` from
importing (e.g. a langchain major-version bump) must fail CI here, not silently
in a skipped job.
"""
from rag.evaluate import build_eval_dataset


class _Doc:
    def __init__(self, text: str) -> None:
        self.page_content = text


class _FakeApp:
    """Stands in for the compiled LangGraph app — no LLM, no network."""

    def invoke(self, state: dict) -> dict:
        return {"answer": "an answer", "documents": [_Doc("a context chunk")]}


def test_build_eval_dataset_has_ragas_schema():
    testset = [
        {"question": "q1", "ground_truth": "g1"},
        {"question": "q2", "ground_truth": "g2"},
    ]
    ds = build_eval_dataset(_FakeApp(), testset)
    assert ds["question"] == ["q1", "q2"]
    assert ds["answer"] == ["an answer", "an answer"]
    assert ds["contexts"] == [["a context chunk"], ["a context chunk"]]
    assert ds["ground_truth"] == ["g1", "g2"]


def test_ragas_pipeline_imports():
    # Regression guard: these imports broke when the stack resolved to
    # langchain v1. If this fails, ragas/langchain versions are incompatible.
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    assert callable(evaluate)
    assert faithfulness is not None
    assert answer_relevancy is not None
    assert context_precision is not None

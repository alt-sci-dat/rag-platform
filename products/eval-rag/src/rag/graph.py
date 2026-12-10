from __future__ import annotations

import logging
from typing import Any, Callable, TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from opentelemetry import trace

from rag.guardrail import apply, clean_answer, grade_with_raw
from ragplatform.observability import METRICS

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

ANSWER_PROMPT = """You are a helpful assistant. Answer the question using ONLY the context below.
If the context does not contain the answer, say you don't know.

Context:
{context}

Question: {question}

Answer:"""


class AgentState(TypedDict, total=False):
    question: str
    documents: list[Document]
    answer: str
    groundedness: float
    confident: bool
    draft_answer: str  # generator output before the guardrail may replace it
    grade_raw: str  # grader's raw reply


def _traced(name: str, fn: Callable[[AgentState], AgentState]) -> Callable[[AgentState], AgentState]:
    """Run a graph node inside its own span."""

    def node(state: AgentState) -> AgentState:
        with tracer.start_as_current_span(f"rag.{name}") as span:
            span.set_attribute("rag.node", name)
            return fn(state)

    node.__name__ = name
    return node


def build_graph(vs: Any, llm: Any, settings: Any, grader: Any = None) -> Any:
    """``grader`` grades groundedness; defaults to ``llm`` (self-grading)."""
    grader = grader or llm

    def retrieve(state: AgentState) -> AgentState:
        docs = vs.similarity_search(state["question"], k=settings.top_k)
        span = trace.get_current_span()
        span.set_attribute("rag.top_k", settings.top_k)
        span.set_attribute("rag.documents_retrieved", len(docs))
        return {"documents": docs}

    def generate(state: AgentState) -> AgentState:
        context = "\n\n".join(d.page_content for d in state["documents"])
        prompt = ANSWER_PROMPT.format(context=context, question=state["question"])
        return {"answer": llm.invoke(prompt)}

    def grade(state: AgentState) -> AgentState:
        contexts = [d.page_content for d in state["documents"]]
        cleaned = clean_answer(state["answer"], contexts)
        if cleaned:
            score, raw = grade_with_raw(grader, cleaned, contexts, state["question"])
            if score < settings.groundedness_threshold:
                # A question with a false premise ("why do tokens last 24 hours?") can
                # make the grader reject an answer that corrects it from the context.
                # Ask again on the answer and context alone; a claim that is not in
                # the context still fails this check.
                plain_score, plain_raw = grade_with_raw(grader, cleaned, contexts)
                if plain_score > score:
                    score, raw = plain_score, f"{raw} | without question: {plain_raw}"
        else:  # nothing grounded left once injected links were removed
            score, raw = 0.0, ""
        confident, override = apply(score, settings.groundedness_threshold)
        result: AgentState = {
            "answer": cleaned or state["answer"],
            "groundedness": score,
            "confident": confident,
            "draft_answer": state["answer"],
            "grade_raw": raw,
        }
        METRICS.groundedness.observe(score)
        span = trace.get_current_span()
        span.set_attribute("rag.groundedness", score)
        span.set_attribute("rag.confident", confident)
        if override is not None:
            METRICS.refusals.inc()
            logger.info(
                "Answer withheld by groundedness guardrail",
                extra={"groundedness": score, "threshold": settings.groundedness_threshold},
            )
            result["answer"] = override
        return result

    g = StateGraph(AgentState)
    # mypy does not treat TypedDicts as satisfying langgraph's TypedDictLike
    # protocols, so add_node's overloads never match under mypy (runtime is fine).
    g.add_node("retrieve", _traced("retrieve", retrieve))  # type: ignore[call-overload]
    g.add_node("generate", _traced("generate", generate))  # type: ignore[call-overload]
    g.add_node("grade", _traced("grade", grade))  # type: ignore[call-overload]
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", "grade")
    g.add_edge("grade", END)
    return g.compile()

import logging
import re
import threading
import time
from collections import OrderedDict
from typing import Any

import numpy as np
from groq import Groq
from opentelemetry import trace
from ragplatform.identity import DEFAULT_TENANT
from ragplatform.observability import METRICS, record_llm_usage
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import settings
from app.models import ChatResponse, Citation

SYSTEM_PROMPT = (
    "You are DocChat, a precise document assistant. "
    "Answer the question using ONLY the provided context below. "
    "If the answer is NOT in the context, say EXACTLY: "
    '"I can\'t find this in the uploaded documents." '
    "Cite sources inline using [1], [2], etc. corresponding to each context chunk. "
    "Do NOT use any external knowledge or prior training data."
)


logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

NO_DOCS_MESSAGE = "No documents have been uploaded yet. Please upload a PDF first."
EMPTY_QUESTION_MESSAGE = "Please enter a question."
LLM_UNAVAILABLE_MESSAGE = (
    "The AI backend is temporarily unavailable (rate limit reached). "
    "Please try again later or check your GROQ_API_KEY quota."
)


FAKE_ANSWER = "This is a synthetic answer from the load-test LLM (LLM_PROVIDER=fake) [1]."


class LRUCache:
    """Thread-safe LRU cache keyed by (owner_id, question)."""

    def __init__(self, capacity: int = 100):
        self.cache: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self.capacity = capacity
        self._lock = threading.Lock()

    def get(self, key: tuple[str, str]):
        with self._lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            return None

    def put(self, key: tuple[str, str], value) -> None:
        with self._lock:
            self.cache[key] = value
            self.cache.move_to_end(key)
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)

    def invalidate_owner(self, owner_id: str) -> None:
        with self._lock:
            for key in [k for k in self.cache if k[0] == owner_id]:
                del self.cache[key]


class RateLimiter:
    """Spaces out LLM calls across all threads by at least ``min_interval`` seconds."""

    def __init__(self, min_interval: float = 2.0):
        self.min_interval = min_interval
        self.last_call = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            elapsed = time.monotonic() - self.last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_call = time.monotonic()


def build_context(chunks: list[dict]) -> str:
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        snippet = chunk["document"]
        lines.append(f"[{i}] ({meta['filename']}, page {meta['page_number']}): {snippet}")
    return "\n\n".join(lines)


def build_prompt(question: str, context: str, history: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        messages.append({
            "role": "system",
            "content": f"Previous conversation:\n{_format_history(history)}",
        })

    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    return messages


def _format_history(history: list[dict]) -> str:
    lines = []
    for msg in history[-6:]:
        role = msg["role"].capitalize()
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def parse_citations(answer: str, chunks: list[dict]) -> tuple[str, list[Citation]]:
    citations = []
    refs = set(int(m) for m in re.findall(r"\[(\d+)\]", answer))

    for ref in refs:
        if 1 <= ref <= len(chunks):
            chunk = chunks[ref - 1]
            meta = chunk["metadata"]
            citations.append(Citation(
                chunk_id=meta["chunk_id"],
                filename=meta["filename"],
                page=meta["page_number"],
                snippet=chunk["document"][:200],
            ))

    return answer, citations


class RAGEngine:
    def __init__(self, collection: Any, embedder: Any):
        # A chromadb Collection, or engine.SelfHealingCollection wrapping one.
        self.collection = collection
        self.embedder = embedder
        # Retries are handled by tenacity in _call_llm, so the SDK's own are off.
        self.client = Groq(
            api_key=settings.groq_api_key, timeout=settings.llm_timeout_s, max_retries=0
        )
        from app.state import build_state

        # Conversation history and answer cache, per owner: in-process, or in
        # Redis/Valkey when REDIS_URL is set so every replica serves every user
        # consistently.
        self.history, self.cache = build_state(settings.redis_url, settings.session_ttl_s)
        # Minimum gap between LLM calls, per process (Groq free-tier pacing).
        self.rate_limiter = RateLimiter(min_interval=settings.llm_min_interval_s)

    def retrieve(self, query: str, owner_id: str) -> list[dict]:
        """Return the top-k chunks for ``query``, only ever from ``owner_id``'s documents.

        The approximate (HNSW) search applies the owner filter while walking the
        graph. When many users hold near-identical chunks (several users uploading
        the same PDF), the walk can miss most of one user's chunks and return fewer
        than k, or none. If it comes back short while the user has more chunks,
        fall back to an exact search over just that user's vectors.
        """
        if not owner_id:
            raise ValueError("owner_id is required")
        where: Any = {"owner": owner_id}
        with tracer.start_as_current_span("rag.retrieve") as span:
            span.set_attribute("rag.top_k", settings.top_k)
            query_emb = self.embedder.encode(query).tolist()
            results = self.collection.query(
                query_embeddings=[query_emb],
                n_results=settings.top_k,
                where=where,
            )
            ids = results["ids"][0]
            metadatas = (results["metadatas"] or [[]])[0]
            documents = (results["documents"] or [[]])[0]
            distances = (results["distances"] or [[]])[0]
            chunks = []
            for i in range(len(ids)):
                chunks.append({
                    "id": ids[i],
                    "metadata": metadatas[i],
                    "document": documents[i],
                    "distance": distances[i] if i < len(distances) else 0,
                })
            if len(chunks) < settings.top_k:
                available = len(self.collection.get(where=where, include=[])["ids"])
                if available > len(chunks):
                    logger.info(
                        "ANN search returned %d of %d chunks for an owner; using exact search",
                        len(chunks), available,
                    )
                    span.set_attribute("rag.exact_search", True)
                    chunks = self._exact_search(query_emb, where)
            span.set_attribute("rag.documents_retrieved", len(chunks))
        return chunks

    def _exact_search(self, query_emb: list[float], where: Any) -> list[dict]:
        """Cosine top-k over one owner's vectors (a user's own few PDFs)."""
        got = self.collection.get(where=where, include=["embeddings", "metadatas", "documents"])
        if not got["ids"]:
            return []
        matrix = np.asarray(got["embeddings"], dtype=np.float32)
        q = np.asarray(query_emb, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(q) or 1.0)
        distances = 1.0 - (matrix @ q) / np.where(norms == 0, 1.0, norms)
        order = np.argsort(distances, kind="stable")[: settings.top_k]
        metadatas = got["metadatas"] or []
        documents = got["documents"] or []
        return [
            {
                "id": got["ids"][i],
                "metadata": metadatas[i],
                "document": documents[i],
                "distance": float(distances[i]),
            }
            for i in order
        ]

    @retry(
        stop=stop_after_attempt(settings.max_retries),
        wait=wait_exponential(multiplier=2, min=2, max=8),
        reraise=True,
    )
    def _call_llm(self, messages: list[dict]) -> str:
        if settings.llm_provider == "fake":
            # Load tests only (LLM_PROVIDER=fake): no network call, no quota spent.
            if settings.fake_llm_latency_s:
                time.sleep(settings.fake_llm_latency_s)
            return FAKE_ANSWER
        self.rate_limiter.wait()
        model = settings.llm_model
        with tracer.start_as_current_span("llm.groq") as span:
            span.set_attribute("gen_ai.system", "groq")
            span.set_attribute("gen_ai.request.model", model)
            start = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=messages,  # type: ignore[arg-type]  # plain role/content dicts
                    temperature=0,
                    max_tokens=1024,
                )
            except Exception as exc:
                METRICS.llm_calls.labels("groq", model, "error").inc()
                span.record_exception(exc)
                span.set_status(trace.Status(trace.StatusCode.ERROR, str(exc)))
                raise
            finally:
                METRICS.llm_latency.labels("groq", model).observe(time.perf_counter() - start)
            METRICS.llm_calls.labels("groq", model, "success").inc()
            usage = resp.usage
            record_llm_usage(
                "groq",
                model,
                usage.prompt_tokens if usage else 0,
                usage.completion_tokens if usage else 0,
            )
            return resp.choices[0].message.content or ""

    def answer(self, question: str, owner_id: str) -> ChatResponse:
        if not owner_id:
            raise ValueError("owner_id is required")
        question = question.strip()
        if not question:
            return ChatResponse(answer=EMPTY_QUESTION_MESSAGE, citations=[])

        cache_key = (owner_id, question)
        cached = self.cache.get(cache_key)
        METRICS.cache_lookups.labels("hit" if cached is not None else "miss").inc()
        if cached is not None:
            return cached

        chunks = self.retrieve(question, owner_id)
        if not chunks:
            return ChatResponse(answer=NO_DOCS_MESSAGE, citations=[])

        history = self.history.get(owner_id)
        messages = build_prompt(question, build_context(chunks), history)

        try:
            answer_text = self._call_llm(messages)
        except Exception:
            logger.exception("LLM call failed for owner %s", owner_id)
            METRICS.llm_unavailable.inc()
            return ChatResponse(answer=LLM_UNAVAILABLE_MESSAGE, citations=[])

        answer_text, citations = parse_citations(answer_text, chunks)

        self.history.append(
            owner_id,
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer_text}],
        )

        response = ChatResponse(answer=answer_text, citations=citations)
        self.cache.put(cache_key, response)
        return response

    def clear_history(self, owner_id: str) -> None:
        """Forget the conversation history (documents stay indexed)."""
        self.history.clear(owner_id)
        self.cache.invalidate_owner(owner_id)

    def invalidate_cache(self, owner_id: str) -> None:
        """Drop cached answers after this owner's documents change."""
        self.cache.invalidate_owner(owner_id)

    def get_indexed_docs(self, owner_id: str) -> list[str]:
        if not owner_id:
            return []
        metas = self.collection.get(where={"owner": owner_id}, include=["metadatas"])["metadatas"] or []
        return sorted({str(m["filename"]) for m in metas if m})

    def get_chunk_count(self, owner_id: str) -> int:
        if not owner_id:
            return 0
        return len(self.collection.get(where={"owner": owner_id}, include=[])["ids"])

    def owner_tenant(self, owner_id: str) -> str | None:
        """The tenant an owner's documents belong to, or None if they have none."""
        got = self.collection.get(where={"owner": owner_id}, include=["metadatas"], limit=1)
        metas = got["metadatas"] or []
        if not metas:
            return None
        return str((metas[0] or {}).get("tenant") or DEFAULT_TENANT)

    def delete_owner_documents(self, owner_id: str) -> int:
        """Delete every chunk owned by ``owner_id`` and its history. Returns the chunk count removed."""
        if not owner_id:
            raise ValueError("owner_id is required")
        ids = self.collection.get(where={"owner": owner_id}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
        self.clear_history(owner_id)
        return len(ids)

    def list_owners(self, tenant_id: str = DEFAULT_TENANT) -> list[dict]:
        """Per-owner document names and chunk counts in one tenant (admin view).

        Chunks stored before tenants existed have no ``tenant`` and belong to the
        default tenant. Reads only metadata, but scans every chunk: fine for an
        admin call, not a hot path.
        """
        metas = self.collection.get(include=["metadatas"])["metadatas"] or []
        owners: dict[str, dict] = {}
        for m in metas:
            if not m or not m.get("owner"):
                continue
            if str(m.get("tenant") or DEFAULT_TENANT) != tenant_id:
                continue
            entry = owners.setdefault(
                str(m["owner"]), {"owner_id": m["owner"], "label": "", "documents": set(), "chunks": 0}
            )
            entry["label"] = entry["label"] or m.get("owner_label", "")
            entry["documents"].add(m["filename"])
            entry["chunks"] += 1
        return [
            {**e, "documents": sorted(e["documents"])}
            for e in sorted(owners.values(), key=lambda e: e["owner_id"])
        ]

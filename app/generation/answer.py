"""Answer pipeline as a stream of events (consumed by the SSE endpoint and the evals).

Order of checks is chosen to spend as little as possible:
  exact cache (Redis GET, ~1 ms)
  -> embed question once (reused for BOTH semantic cache and vector search)
  -> semantic cache (1 pgvector query)
  -> retrieve (or a spread of the document, see overview.py); if confidence is low, answer IDK WITHOUT calling the LLM
  -> LLM stream -> resolve citations -> write caches
"""
import time
from dataclasses import dataclass, field
from typing import Iterator

from app.config import IDK_ANSWER
from app.generation.citations import is_idk, resolve_citations, source_dict
from app.generation.prompt import build_messages
from app.llm import LLMError, Usage
from app.retrieval.overview import is_overview_question, mentions_document, overview_chunks, title_chunk
from app.retrieval.search import Mode, Retrieval, retrieve
from app.services import Services


@dataclass
class Event:
    type: str  # sources | token | done | error
    data: dict = field(default_factory=dict)


@dataclass
class Outcome:
    """Filled in as the stream runs; read it after the generator is exhausted."""
    answer: str = ""
    sources: list[dict] = field(default_factory=list)
    cache: str = "miss"          # exact | semantic | miss
    outcome: str = "answered"    # answered | idk | error
    usage: Usage = field(default_factory=Usage)
    latency_ms: int = 0
    context: list = field(default_factory=list)  # hits given to the LLM (for faithfulness eval)
    cached_question: str | None = None


def answer_stream(
    svc: Services,
    question: str,
    out: Outcome,
    *,
    use_cache: bool = True,
    mode: Mode = "hybrid",
    doc_id: str | None = None,  # answer from this document only
) -> Iterator[Event]:
    s = svc.settings
    start = time.monotonic()

    def finish() -> Event:
        out.latency_ms = int((time.monotonic() - start) * 1000)
        return Event("done", {"answer": out.answer, "sources": out.sources, "cache": out.cache, "outcome": out.outcome})

    if use_cache and (hit := svc.exact_cache.get(question, doc_id)):
        out.answer, out.sources, out.cache = hit["answer"], hit["sources"], "exact"
        out.outcome = "idk" if is_idk(out.answer) else "answered"
        yield Event("sources", {"sources": out.sources})
        yield Event("token", {"text": out.answer})
        yield finish()
        return

    qvec = svc.embedder.embed_query(question)

    if use_cache and (hit := svc.semantic_cache.get(qvec, doc_id)):
        out.answer, out.sources, out.cache = hit["answer"], hit["sources"], "semantic"
        out.cached_question = hit["question"]
        yield Event("sources", {"sources": out.sources})
        yield Event("token", {"text": out.answer})
        yield finish()
        return

    if is_overview_question(question):  # about the whole document: similarity search can't answer it
        ret = Retrieval(hits=overview_chunks(svc.pool, doc_id=doc_id), confidence=1.0)
    else:
        ret = retrieve(svc.pool, question, qvec, k=s.top_k, candidates=s.candidates, mode=mode,
                       reranker=svc.reranker, doc_id=doc_id)
        about_doc = mentions_document(question)  # partly about the document itself: title page + a few others
        extra = overview_chunks(svc.pool, k=4, doc_id=doc_id) if about_doc else title_chunk(svc.pool, doc_id)
        seen = {h.chunk_id for h in extra}
        rest = [h for h in ret.hits if h.chunk_id not in seen]
        ret = Retrieval(hits=extra + rest[:max(0, s.top_k - len(extra))], confidence=1.0 if about_doc else ret.confidence)
    out.context = ret.hits
    if not ret.hits or ret.confidence < s.min_context_score:
        out.answer, out.outcome = IDK_ANSWER, "idk"
        yield Event("sources", {"sources": []})
        yield Event("token", {"text": out.answer})
        if use_cache:
            svc.exact_cache.set(question, out.answer, [], doc_id)
        yield finish()
        return

    # Send all candidate sources first so the UI can render [n] chips while tokens stream.
    yield Event("sources", {"sources": [source_dict(i, h) for i, h in enumerate(ret.hits, start=1)]})
    parts: list[str] = []
    try:
        for item in svc.llm.stream(build_messages(question, ret.hits)):
            if isinstance(item, Usage):
                out.usage = item
            else:
                parts.append(item)
                yield Event("token", {"text": item})
    except LLMError as e:
        out.outcome = "error"
        out.latency_ms = int((time.monotonic() - start) * 1000)
        yield Event("error", {"message": "The answer service is busy or timed out. Please try again.", "detail": str(e)})
        return

    out.answer, out.sources = resolve_citations("".join(parts), ret.hits)
    if is_idk(out.answer):
        out.answer, out.sources, out.outcome = IDK_ANSWER, [], "idk"
    if use_cache:
        svc.exact_cache.set(question, out.answer, out.sources, doc_id)
        if out.outcome == "answered":  # never semantically reuse an IDK: a false hit would hide a real answer
            svc.semantic_cache.set(question, qvec, out.answer, out.sources, doc_id)
    yield finish()

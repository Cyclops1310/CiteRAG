"""CORE — cross-encoder reranking.

Bi-encoder (bge-small): query and chunk embedded SEPARATELY -> fast, precomputable, but
the model never sees them together. Cross-encoder (bge-reranker-base): reads
"[query] [SEP] [chunk]" jointly, so attention can compare every query word with every
chunk word -> more accurate, but one forward pass per (query, chunk) pair at query time.
So: cheap retrieval for top-20 candidates, expensive reranking on just those 20.
Keep it only if eval shows the recall/MRR gain is worth the latency (Day 6).
"""
from typing import Protocol

from app.retrieval.types import Hit


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, device="cpu", max_length=512)

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.text) for h in hits], batch_size=16)
        ranked = sorted(zip(hits, scores), key=lambda p: -float(p[1]))
        return [h.with_score(float(s)) for h, s in ranked[:top_n]]

"""Retrieval pipeline: vector + keyword -> RRF -> (optional) rerank -> top k.

`confidence` is the best COSINE similarity among the vector candidates. We use it for the
"I don't know" decision because, unlike RRF scores (which only encode rank) it is an
absolute measure of how close the best chunk is to the question.
"""
from dataclasses import dataclass
from typing import Literal

import numpy as np
from psycopg_pool import ConnectionPool

from app.retrieval.fusion import rrf
from app.retrieval.keyword import keyword_search
from app.retrieval.rerank import Reranker
from app.retrieval.types import Hit
from app.retrieval.vector import vector_search

Mode = Literal["vector", "keyword", "hybrid"]


@dataclass
class Retrieval:
    hits: list[Hit]
    confidence: float


def retrieve(
    pool: ConnectionPool,
    query: str,
    query_vec: np.ndarray,
    *,
    k: int,
    candidates: int = 20,
    mode: Mode = "hybrid",
    reranker: Reranker | None = None,
    doc_id: str | None = None,  # None = search every document
) -> Retrieval:
    vec_hits = vector_search(pool, query_vec, candidates, doc_id) if mode in ("vector", "hybrid") else []
    kw_hits = keyword_search(pool, query, candidates, doc_id) if mode in ("keyword", "hybrid") else []

    if mode == "vector":
        fused = vec_hits
    elif mode == "keyword":
        fused = kw_hits
    else:
        fused = rrf([vec_hits, kw_hits], top_n=candidates)

    hits = reranker.rerank(query, fused, k) if reranker else fused[:k]
    confidence = max((h.score for h in vec_hits), default=0.0) if vec_hits else (1.0 if kw_hits else 0.0)
    return Retrieval(hits=hits, confidence=confidence)

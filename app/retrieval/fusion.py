"""CORE — Reciprocal Rank Fusion.

    RRF(d) = sum over rankers r of  1 / (k + rank_r(d)),   rank is 1-based

Why ranks, not scores: cosine similarity (0..1) and ts_rank_cd (unbounded, tiny) are on
different scales, so adding them is meaningless. RRF only uses positions.
k=60 (from the original paper, Cormack et al. 2009) flattens the curve so that being #1
in one list doesn't completely dominate being #3 in both.
A document missing from one list simply gets no contribution from it.
"""
from app.retrieval.types import Hit


def rrf(result_lists: list[list[Hit]], k: int = 60, top_n: int | None = None) -> list[Hit]:
    scores: dict[int, float] = {}
    first_seen: dict[int, Hit] = {}
    for hits in result_lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(hit.chunk_id, hit)
    # Tie-break on chunk_id so results are deterministic (eval numbers must be reproducible).
    ordered = sorted(scores, key=lambda cid: (-scores[cid], cid))
    if top_n is not None:
        ordered = ordered[:top_n]
    return [first_seen[cid].with_score(scores[cid]) for cid in ordered]

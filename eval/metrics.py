"""CORE — retrieval metrics. Relevance unit = (doc_id, page).

recall@k: fraction of the question's gold (doc, page) pairs that appear in the top k.
          With one gold page per question this is a hit-rate: 1 or 0.
MRR:      mean over questions of 1/rank of the FIRST relevant result (0 if none in the
          list). Recall says "did we find it", MRR says "how high up".
Two chunks from the same gold page count once: duplicates must not inflate recall.
Unanswerable questions (no gold) are excluded from retrieval metrics; they are scored
by the answer eval (did we say "I don't know"?).
"""
from statistics import mean

Ref = tuple[str, int]  # (doc_id, page)


def recall_at_k(retrieved: list[Ref], gold: set[Ref], k: int) -> float:
    if not gold:
        raise ValueError("recall is undefined without gold references")
    return len(set(retrieved[:k]) & gold) / len(gold)


def reciprocal_rank(retrieved: list[Ref], gold: set[Ref]) -> float:
    for rank, ref in enumerate(retrieved, start=1):
        if ref in gold:
            return 1.0 / rank
    return 0.0


def summarize(per_question: list[dict], k: int) -> dict:
    """per_question items: {"retrieved": [Ref...], "gold": set[Ref]}"""
    scored = [q for q in per_question if q["gold"]]
    if not scored:
        return {"n": 0, f"recall@{k}": 0.0, "mrr": 0.0}
    return {
        "n": len(scored),
        f"recall@{k}": mean(recall_at_k(q["retrieved"], q["gold"], k) for q in scored),
        "mrr": mean(reciprocal_rank(q["retrieved"], q["gold"]) for q in scored),
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))
    return s[idx]

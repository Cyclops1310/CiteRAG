import pytest

from eval.metrics import percentile, recall_at_k, reciprocal_rank, summarize

A, B, C = ("d", 1), ("d", 2), ("e", 1)


def test_recall_at_k_counts_only_top_k():
    assert recall_at_k([C, A], {A}, 1) == 0.0
    assert recall_at_k([C, A], {A}, 2) == 1.0


def test_recall_duplicates_do_not_inflate():
    assert recall_at_k([A, A, A], {A, B}, 3) == 0.5


def test_recall_requires_gold():
    with pytest.raises(ValueError):
        recall_at_k([A], set(), 5)


def test_reciprocal_rank():
    assert reciprocal_rank([C, B, A], {A, B}) == 0.5  # first relevant at rank 2
    assert reciprocal_rank([C], {A}) == 0.0


def test_summarize_skips_unanswerable():
    m = summarize([{"retrieved": [A], "gold": {A}}, {"retrieved": [C, A], "gold": {A}}, {"retrieved": [A], "gold": set()}], k=1)
    assert m["n"] == 2
    assert m["recall@1"] == 0.5
    assert m["mrr"] == 0.75


def test_percentile():
    assert percentile([], 50) == 0.0
    assert percentile([5, 1, 3], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95

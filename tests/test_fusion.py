from app.retrieval.fusion import rrf
from app.retrieval.types import Hit


def h(cid, score=0.0):
    return Hit(cid, "doc", "Doc", 1, cid, f"text {cid}", score)


def test_rrf_rewards_agreement_over_single_top_rank():
    vec = [h(1), h(2), h(3)]
    kw = [h(3), h(4), h(2)]
    fused = rrf([vec, kw], k=60)
    # 3: 1/63 + 1/61, 2: 1/62 + 1/63, 1: 1/61 only
    assert [x.chunk_id for x in fused][:3] == [3, 2, 1]


def test_rrf_scores_and_missing_lists():
    fused = rrf([[h(1)], []], k=60)
    assert fused[0].score == 1 / 61


def test_rrf_top_n_and_deterministic_ties():
    fused = rrf([[h(2), h(1)], [h(1), h(2)]], k=60, top_n=1)
    assert len(fused) == 1 and fused[0].chunk_id == 1  # tie broken by chunk_id


def test_rrf_ignores_raw_scores():
    a = rrf([[h(1, 0.99), h(2, 0.01)]])
    b = rrf([[h(1, 5.0), h(2, 4.9)]])
    assert [x.score for x in a] == [x.score for x in b]

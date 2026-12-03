"""Cache replay: hit rate, latency, LLM cost saved, and FALSE semantic hits.

    python -m eval.replay_cache [eval/replay.jsonl]

replay.jsonl lines: {"group": "attendance-min", "question": "..."}
Questions with the same group need the same answer (paraphrases). A semantic hit whose
cached question belongs to a DIFFERENT group is a false hit: the user got someone
else's answer. Clears both caches first so the run is reproducible.
"""
import json
import sys
import time
from pathlib import Path

from app.config import Settings
from app.generation.answer import Outcome, answer_stream
from app.services import build_services
from eval.dataset import append_results
from eval.metrics import percentile


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "replay.jsonl")
    items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    s = Settings()
    svc = build_services(s)
    for key in svc.redis.scan_iter("rag:ans:*"):
        svc.redis.delete(key)
    with svc.pool.connection() as conn:
        conn.execute("TRUNCATE semantic_cache")

    group_of = {it["question"]: it["group"] for it in items}
    stats = {"exact": 0, "semantic": 0, "miss": 0, "false_hits": 0}
    lat = {"hit": [], "miss": []}
    cost_paid, miss_costs = 0.0, []
    for it in items:
        out = Outcome()
        t0 = time.perf_counter()
        for _ in answer_stream(svc, it["question"], out):
            pass
        ms = (time.perf_counter() - t0) * 1000
        stats[out.cache] += 1
        lat["miss" if out.cache == "miss" else "hit"].append(ms)
        cost_paid += out.usage.cost_usd
        if out.cache == "miss" and out.usage.cost_usd:
            miss_costs.append(out.usage.cost_usd)
        if out.cache == "semantic" and group_of.get(out.cached_question) != it["group"]:
            stats["false_hits"] += 1
            print(f"FALSE HIT: {it['question']!r} got answer for {out.cached_question!r}")

    n = len(items)
    hits = stats["exact"] + stats["semantic"]
    avg_miss_cost = sum(miss_costs) / len(miss_costs) if miss_costs else 0.0
    saved = hits * avg_miss_cost
    summary = (f"n={n} hit_rate={hits / n:.3f} (exact {stats['exact']}, semantic {stats['semantic']}), "
               f"false semantic hits={stats['false_hits']}, p50 hit={percentile(lat['hit'], 50):.0f}ms "
               f"p50 miss={percentile(lat['miss'], 50):.0f}ms, cost paid=${cost_paid:.6f}, est. saved=${saved:.6f}")
    print(summary)
    append_results(f"### Cache replay — threshold {s.semantic_cache_threshold}\n{summary}")


if __name__ == "__main__":
    main()

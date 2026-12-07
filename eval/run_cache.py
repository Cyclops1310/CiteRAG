"""Cache replay on the short-question documents: latency, LLM calls and cost saved, FALSE hits.

    python -m eval.run_cache --note "threshold 0.95"

eval/replay_short.jsonl lines: {"doc": "resume", "group": "email", "question": "mail id"}
Same group = same answer is correct (repeats and rewordings). A semantic hit whose cached
question is in a DIFFERENT group is a false hit: the user got another question's answer.

Runs on its own database (rag_eval) and Redis db 1, starting with both caches empty, so it
never touches the live app's caches. The hit rate depends entirely on how many repeats the
replay file has: it describes this file, not real traffic. Latency and cost per call don't.
"""
import argparse
import dataclasses
import json
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from app.config import Settings
from app.db import to_vector
from app.generation.answer import Outcome, answer_stream
from eval.dataset import append_results
from eval.metrics import percentile
from eval.run_short import eval_services


def nearest_cached(svc, question: str, doc_id: str) -> tuple[str, float] | None:
    """Closest cached question for this document, at any similarity (to see the threshold margin)."""
    qvec = svc.embedder.embed_query(question)
    with svc.pool.connection() as conn:
        return conn.execute(
            "SELECT question, 1 - (embedding <=> %(q)s::vector) FROM semantic_cache "
            "WHERE model = %(m)s AND doc_id = %(d)s ORDER BY embedding <=> %(q)s::vector LIMIT 1",
            {"q": to_vector(qvec), "m": svc.semantic_cache.model, "d": doc_id},
        ).fetchone()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="")
    ap.add_argument("--tpm", type=int, default=7000)
    ap.add_argument("--file", default=str(Path(__file__).parent / "replay_short.jsonl"))
    args = ap.parse_args()
    s = Settings()
    s = dataclasses.replace(s, redis_url=urlunparse(urlparse(s.redis_url)._replace(path="/1")))
    svc = eval_services(s)
    svc.redis.flushdb()  # db 1 belongs to the evals only
    with svc.pool.connection() as conn:
        conn.execute("TRUNCATE semantic_cache")
        doc_ids = [r[0] for r in conn.execute("SELECT doc_id FROM documents")]
    items = [json.loads(l) for l in Path(args.file).read_text(encoding="utf-8").splitlines() if l.strip()]

    group_of: dict[tuple[str, str], str] = {}
    counts = {"exact": 0, "semantic": 0, "miss": 0}
    lat: dict[str, list[float]] = {"exact": [], "semantic": [], "miss": []}
    false_hits, llm_costs, llm_tokens = [], [], []
    same_group_sims, other_group_sims = [], []
    for it in items:
        doc_id = next(d for d in doc_ids if d.startswith(it["doc"]))
        near = nearest_cached(svc, it["question"], doc_id)
        if near and near[0] != it["question"]:
            (same_group_sims if group_of.get((doc_id, near[0])) == it["group"] else other_group_sims).append(near[1])
        for attempt in range(3):
            out = Outcome()
            t0 = time.perf_counter()
            for _ in answer_stream(svc, it["question"], out, doc_id=doc_id):
                pass
            ms = (time.perf_counter() - t0) * 1000
            if out.outcome != "error":
                break
            print("   LLM error, retrying in 30 s", flush=True)
            time.sleep(30)
        group_of.setdefault((doc_id, it["question"]), it["group"])
        counts[out.cache] += 1
        lat[out.cache].append(ms)
        bad = out.cache == "semantic" and group_of.get((doc_id, out.cached_question)) != it["group"]
        if bad:
            false_hits.append(f"{it['question']!r} got the answer to {out.cached_question!r}")
        used = out.usage.prompt_tokens + out.usage.completion_tokens
        if used:
            llm_costs.append(out.usage.cost_usd)
            llm_tokens.append(used)
        sim = f" sim={near[1]:.3f} to {near[0]!r}" if near else ""
        print(f"{out.cache:8} {ms:7.0f} ms {'FALSE HIT ' if bad else ''}{it['question']!r}{sim}", flush=True)
        time.sleep(used / args.tpm * 60)

    n = len(items)
    hits = counts["exact"] + counts["semantic"]
    per_call = sum(llm_costs) / len(llm_costs) if llm_costs else 0.0
    no_cache_cost = per_call * n  # every question would have called the LLM
    lines = [
        f"### Cache replay — {datetime.now():%Y-%m-%d %H:%M} {args.note}".rstrip(),
        f"n={n} questions ({len(set(group_of.values()))} distinct meanings), model {svc.llm.model}, "
        f"semantic threshold {s.semantic_cache_threshold}, price ${s.llm_price_in_per_m}/${s.llm_price_out_per_m} per M tokens in/out",
        "", "| | count | p50 latency | p95 latency |", "|---|---|---|---|",
        *(f"| {k} | {counts[k]} | {percentile(lat[k], 50):.0f} ms | {percentile(lat[k], 95):.0f} ms |" for k in ("miss", "exact", "semantic")),
        "",
        f"Hit rate {hits}/{n} = {hits / n:.0%} (depends on the replay file's repeats). False semantic hits: {len(false_hits)}.",
        f"LLM calls {len(llm_costs)} instead of {n}; avg {sum(llm_tokens) // max(len(llm_tokens), 1)} tokens and ${per_call:.6f} per call "
        f"(${per_call * 1000:.3f} per 1,000 uncached questions). Cost ${sum(llm_costs):.6f} vs ${no_cache_cost:.6f} without caches.",
        f"Nearest cached rewording of the SAME question: min sim {min(same_group_sims, default=0):.3f}, max {max(same_group_sims, default=0):.3f}. "
        f"Nearest cached DIFFERENT question: max sim {max(other_group_sims, default=0):.3f}.",
        *(f"- FALSE HIT: {f}" for f in false_hits),
    ]
    print("\n".join(lines))
    append_results("\n".join(lines))
    svc.pool.close()


if __name__ == "__main__":
    main()

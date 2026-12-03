"""Retrieval eval: recall@k, MRR and latency for each retrieval config.

    python -m eval.run_retrieval                       # vector, keyword, hybrid
    python -m eval.run_retrieval --rerank              # + hybrid+rerank
    python -m eval.run_retrieval --modes hybrid --note "chunk 300/60"

Appends a table to eval/results.md so every change has a recorded number.
"""
import argparse
import time
from datetime import datetime

from app.config import Settings
from app.db import make_pool
from app.embeddings import BgeEmbedder
from app.retrieval.rerank import CrossEncoderReranker
from app.retrieval.search import retrieve
from eval.dataset import append_results, load_questions
from eval.metrics import percentile, summarize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="vector,keyword,hybrid")
    ap.add_argument("--rerank", action="store_true", help="also run hybrid + cross-encoder rerank")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    s = Settings()
    pool = make_pool(s.database_url)
    embedder = BgeEmbedder(s.embed_model)
    questions = [q for q in load_questions() if q["answerable"]]

    configs = [(m, None) for m in args.modes.split(",")]
    if args.rerank:
        configs.append(("hybrid", CrossEncoderReranker(s.rerank_model)))

    rows = []
    for mode, reranker in configs:
        per_q, latencies = [], []
        for q in questions:
            t0 = time.perf_counter()
            qvec = embedder.embed_query(q["question"])
            ret = retrieve(pool, q["question"], qvec, k=args.k, candidates=s.candidates, mode=mode, reranker=reranker)
            latencies.append((time.perf_counter() - t0) * 1000)
            per_q.append({"retrieved": [(h.doc_id, h.page) for h in ret.hits], "gold": q["gold_refs"]})
        m = summarize(per_q, args.k)
        name = mode + ("+rerank" if reranker else "")
        rows.append((name, m, percentile(latencies, 50), percentile(latencies, 95)))
        print(f"{name:16s} recall@{args.k}={m[f'recall@{args.k}']:.3f}  MRR={m['mrr']:.3f}  p50={rows[-1][2]:.0f}ms  p95={rows[-1][3]:.0f}ms")

    md = [f"### Retrieval — {datetime.now():%Y-%m-%d %H:%M} {args.note}".rstrip(),
          f"n={len(questions)} answerable questions, k={args.k}, chunk={s.chunk_size_words}/{s.chunk_overlap_words} words, candidates={s.candidates}",
          "", f"| config | recall@{args.k} | MRR | p50 ms | p95 ms |", "|---|---|---|---|---|"]
    for name, m, p50, p95 in rows:
        md.append(f"| {name} | {m[f'recall@{args.k}']:.3f} | {m['mrr']:.3f} | {p50:.0f} | {p95:.0f} |")
    append_results("\n".join(md))


if __name__ == "__main__":
    main()

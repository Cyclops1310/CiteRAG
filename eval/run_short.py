"""Short-question check through the full pipeline (retrieval + real LLM, caches off).

    python -m eval.run_short --note "baseline"

Uses its own database (rag_eval), so uploading or removing PDFs in the app can't disturb a run.
Documents: eval/short_docs/*.txt, plus the PDFs in data/pdfs/ (the 'supply' questions need theirs).

Pass rules (string checks, no LLM judge):
  answerable: the answer matches the `expect` regex
  absent:     says the PDF doesn't have it (full refusal or "does not mention ...")
  off-topic:  full refusal
Small and tuned-on, so it catches regressions; it does not replace the 50-question eval set.
Each question's `doc` is a prefix of the loaded document's id. Waits between questions to
stay under a free-tier tokens-per-minute limit (--tpm).
"""
import argparse
import dataclasses
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import psycopg

from app.config import Settings
from app.generation.answer import Outcome, answer_stream
from app.ingest.pipeline import ingest_dir, ingest_document
from app.migrate import migrate
from app.services import build_services
from eval.dataset import append_results

NEGATION = re.compile(r"\b(not|no|don't|doesn't|isn't|without)\b")


def passed(q: dict, out: Outcome) -> bool:
    if out.outcome == "error":
        return False
    if q["kind"] == "answerable":
        if "reject" in q and re.search(q["reject"], out.answer, re.IGNORECASE):
            return False
        return out.outcome == "answered" and re.search(q["expect"], out.answer, re.IGNORECASE) is not None
    if q["kind"] == "absent":
        return out.outcome == "idk" or NEGATION.search(out.answer.lower().replace("’", "'")) is not None
    return out.outcome == "idk"


def eval_services(s: Settings):
    with psycopg.connect(s.database_url, autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = 'rag_eval'").fetchone():
            conn.execute("CREATE DATABASE rag_eval")
    url = urlunparse(urlparse(s.database_url)._replace(path="/rag_eval"))
    migrate(url)
    svc = build_services(dataclasses.replace(s, database_url=url))
    for path in sorted((Path(__file__).parent / "short_docs").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        ingest_document(svc.pool, svc.embedder, doc_id=path.stem, title=path.stem.replace("-", " ").title(), source_path=path.name,
                        sha256=hashlib.sha256(text.encode()).hexdigest(), pages=[text],
                        chunk_size=s.chunk_size_words, chunk_overlap=s.chunk_overlap_words)
    ingest_dir(svc.pool, svc.embedder, Path("data/pdfs"), s.chunk_size_words, s.chunk_overlap_words)
    return svc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--note", default="")
    ap.add_argument("--tpm", type=int, default=7000)
    args = ap.parse_args()
    s = Settings()
    svc = eval_services(s)
    with svc.pool.connection() as conn:
        doc_ids = [r[0] for r in conn.execute("SELECT doc_id FROM documents")]
    questions = [json.loads(line) for line in (Path(__file__).parent / "questions_short.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    score: dict[str, list[bool]] = {}
    tokens = errors = 0
    for q in questions:
        doc_id = next((d for d in doc_ids if d.startswith(q["doc"])), None)
        if doc_id is None:
            raise SystemExit(f"No loaded PDF starts with {q['doc']!r}")
        for attempt in range(3):
            out = Outcome()
            for ev in answer_stream(svc, q["question"], out, use_cache=False, doc_id=doc_id):
                if ev.type == "error":
                    print("   LLM error:", ev.data["detail"][:160], flush=True)
            if out.outcome != "error":
                break
            time.sleep(30)
        errors += out.outcome == "error"
        ok = passed(q, out)
        score.setdefault(q["kind"], []).append(ok)
        used = out.usage.prompt_tokens + out.usage.completion_tokens
        tokens += used
        print(f"{'PASS' if ok else 'FAIL'} [{q['kind']}/{out.outcome}] {q['question']} -> {out.answer[:230]!r}", flush=True)
        time.sleep(used / args.tpm * 60)

    cells = {k: f"{sum(v)}/{len(v)}" for k, v in score.items()}
    print(cells, "avg tokens", tokens // len(questions), "errors", errors)
    append_results("\n".join([
        f"### Short questions — {datetime.now():%Y-%m-%d %H:%M} {args.note}".rstrip(),
        f"n={len(questions)}, model {svc.llm.model}, TOP_K={s.top_k}, MIN_CONTEXT_SCORE={s.min_context_score}, LLM errors={errors}",
        "", "| answerable | absent | off-topic | avg tokens/question |", "|---|---|---|---|",
        f"| {cells['answerable']} | {cells['absent']} | {cells['off-topic']} | {tokens // len(questions)} |"]))
    svc.pool.close()


if __name__ == "__main__":
    main()

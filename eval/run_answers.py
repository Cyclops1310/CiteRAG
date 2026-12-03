"""Answer eval: correctness + faithfulness via LLM-as-judge.

    python -m eval.run_answers

- correctness: does the answer match the reference answer? For unanswerable questions,
  correct == the system said "I don't know".
- faithfulness: is every claim supported by the retrieved context? (catches answers that
  are right by luck from the model's own knowledge, which we don't want either)
Writes eval/answers_<ts>.jsonl and eval/manual_check_<ts>.csv (15 random rows) so you
can grade those by hand and measure judge agreement.
"""
import csv
import json
import random
import re
from datetime import datetime
from pathlib import Path

from app.config import IDK_ANSWER, Settings
from app.generation.answer import Outcome, answer_stream
from app.generation.citations import is_idk
from app.llm import complete
from app.services import build_services
from eval.dataset import append_results, load_questions

JUDGE_PROMPT = """You are grading a question-answering system. Reply with ONLY a JSON object.

Question: {question}
Reference answer: {reference}
System answer: {answer}
Retrieved context:
{context}

Grade:
- "correct": 1 if the system answer gives the same essential facts as the reference answer (wording may differ), else 0.
- "faithful": 1 if every factual claim in the system answer is supported by the retrieved context, else 0. An "I don't know" answer is faithful.
- "reason": one short sentence.

JSON:"""


def judge(svc, q: dict, out: Outcome) -> dict:
    if not q["answerable"]:
        return {"correct": int(is_idk(out.answer)), "faithful": 1, "reason": "unanswerable: correct iff IDK"}
    if is_idk(out.answer):
        return {"correct": 0, "faithful": 1, "reason": "said IDK on an answerable question"}
    context = "\n\n".join(f"[{h.doc_title}, p. {h.page}] {h.text}" for h in out.context)
    text, _ = complete(svc.llm, [{"role": "user", "content": JUDGE_PROMPT.format(
        question=q["question"], reference=q.get("reference_answer", ""), answer=out.answer, context=context)}], max_tokens=1000)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        g = json.loads(m.group(0)) if m else {}
        return {"correct": int(g["correct"]), "faithful": int(g["faithful"]), "reason": str(g.get("reason", ""))}
    except (KeyError, ValueError, TypeError):
        return {"correct": 0, "faithful": 0, "reason": f"judge output unparseable: {text[:100]}"}


def main() -> None:
    s = Settings()
    svc = build_services(s)
    questions = load_questions()
    ts = f"{datetime.now():%Y%m%d_%H%M}"
    rows = []
    for q in questions:
        out = Outcome()
        for _ in answer_stream(svc, q["question"], out, use_cache=False):
            pass
        g = judge(svc, q, out)
        rows.append({"id": q["id"], "question": q["question"], "answerable": q["answerable"],
                     "reference": q.get("reference_answer", ""), "answer": out.answer, **g,
                     "cost_usd": out.usage.cost_usd, "latency_ms": out.latency_ms})
        print(f"{q['id']}: correct={g['correct']} faithful={g['faithful']}  {g['reason'][:70]}")

    outdir = Path(__file__).parent
    with (outdir / f"answers_{ts}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sample = random.Random(0).sample(rows, min(15, len(rows)))
    with (outdir / f"manual_check_{ts}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "question", "reference", "answer", "correct", "faithful", "my_correct", "my_faithful"])
        w.writeheader()
        for r in sample:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})

    n = len(rows)
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    correct = sum(r["correct"] for r in rows) / n
    faithful = sum(r["faithful"] for r in rows) / n
    idk_on_answerable = sum(r["answer"] == IDK_ANSWER for r in ans) / len(ans) if ans else 0
    idk_ok = sum(r["correct"] for r in unans) / len(unans) if unans else 0
    avg_cost = sum(r["cost_usd"] for r in rows) / n
    print(f"\ncorrect={correct:.3f} faithful={faithful:.3f} false-IDK={idk_on_answerable:.3f} IDK-on-unanswerable={idk_ok:.3f}")
    append_results("\n".join([
        f"### Answers — {datetime.now():%Y-%m-%d %H:%M} (model {svc.llm.model}, judge = same model)",
        f"n={n} ({len(ans)} answerable, {len(unans)} unanswerable), MIN_CONTEXT_SCORE={s.min_context_score}",
        "", "| correctness | faithfulness | false IDK (answerable) | IDK on unanswerable | avg cost/query USD |",
        "|---|---|---|---|---|",
        f"| {correct:.3f} | {faithful:.3f} | {idk_on_answerable:.3f} | {idk_ok:.3f} | {avg_cost:.6f} |",
        f"Manual check file: eval/manual_check_{ts}.csv (fill my_correct/my_faithful, then report judge agreement).",
    ]))


if __name__ == "__main__":
    main()

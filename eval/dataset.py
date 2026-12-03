"""Load the eval set: eval/questions.jsonl (one JSON object per line).

{"id": "q01", "question": "...", "gold": [{"doc_id": "academic-regulations-2023", "page": 12}],
 "reference_answer": "75%", "answerable": true}

Unanswerable questions: "gold": [], "answerable": false  (the right answer is "I don't know").
"""
import json
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "questions.jsonl"


def load_questions(path: Path = DEFAULT_PATH) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Copy eval/questions.example.jsonl and write your 50 real questions.")
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        q = json.loads(line)
        q.setdefault("answerable", bool(q.get("gold")))
        q["gold_refs"] = {(g["doc_id"], int(g["page"])) for g in q.get("gold", [])}
        if q["answerable"] and not q["gold_refs"]:
            raise SystemExit(f"line {n}: answerable question needs gold refs")
        items.append(q)
    return items


def append_results(markdown: str, path: Path = Path(__file__).parent / "results.md") -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(markdown.rstrip() + "\n\n")

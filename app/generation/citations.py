"""CORE — citation post-processing.

The model writes [1], [2][3], sometimes [1, 2] or 【1】 / 【1†L3】 (gpt-oss habit). We:
  1. keep only numbers that point at a real context item (drop hallucinated [7] when k=5),
  2. rewrite each to [Doc Title, p. N],
  3. return the list of sources actually cited (one per page, in first-cited order).
Two chunks of the same page are one citation for the reader, so repeats are collapsed.
"""
import re

from app.config import IDK_ANSWER
from app.retrieval.types import Hit

CITE_RE = re.compile(r"[\[【]\s*(\d+(?:\s*,\s*\d+)*)\s*(?:†[^\]】]*)?[\]】]")
BOLD_RE = re.compile(r"\*\*(\S(?:[^*\n]*\S)?)\*\*")


def source_dict(n: int, h: Hit) -> dict:
    return {"n": n, "doc_id": h.doc_id, "title": h.doc_title, "page": h.page}


def resolve_citations(answer: str, hits: list[Hit]) -> tuple[str, list[dict]]:
    cited: list[dict] = []
    seen: set[tuple[str, int]] = set()

    def repl(m: re.Match) -> str:
        refs = []
        for n in map(int, m.group(1).split(",")):
            if not 1 <= n <= len(hits):
                continue  # invalid reference -> drop it
            h = hits[n - 1]
            if (h.doc_id, h.page) not in seen:
                seen.add((h.doc_id, h.page))
                cited.append(source_dict(n, h))
            refs.append(f"[{h.doc_title}, p. {h.page}]")
        return "".join(refs)

    text = CITE_RE.sub(repl, BOLD_RE.sub(r"\1", answer))
    text = re.sub(r"(\[[^\[\]]+, p\. \d+\])(?:\s*\1)+", r"\1", text)  # same page twice in a row
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text).strip()  # tidy spaces left by dropped refs
    return text, cited


def is_idk(answer: str) -> bool:
    return IDK_ANSWER.lower().rstrip(".") in answer.lower()

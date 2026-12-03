"""CORE — chunking. You must be able to explain every line of this file.

Design choices (defend these in interviews):
- Chunks never cross a page boundary, so every chunk has exactly ONE page number and
  the [doc, page] citation is always correct. Cost: a short last-paragraph on a page
  becomes a small chunk, and a sentence split across pages is cut.
- Size and overlap are in words (a cheap proxy for tokens: ~1.3 tokens/word in English).
  bge-small truncates at 512 tokens, so 200 words stays well inside the window.
- Overlap means a fact sitting on a chunk boundary is fully inside at least one chunk.
- No tail duplication: we stop as soon as a window reaches the end of the page, so the
  last chunk is never a pure subset of the previous one.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    page: int          # 1-based
    chunk_index: int   # 0-based, across the whole document
    text: str


def normalize(text: str) -> str:
    # PDF extraction gives hyphenated line breaks ("regu-\nlation") and ragged whitespace.
    # It can also emit NUL/control characters, which Postgres TEXT rejects outright.
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if size <= 0:
        raise ValueError("size must be > 0")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    if not words:
        return []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(words[start:start + size])
        if start + size >= len(words):
            break
    return out


def chunk_pages(pages: list[str], size: int = 200, overlap: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, raw in enumerate(pages, start=1):
        words = normalize(raw).split(" ") if raw.strip() else []
        for w in window(words, size, overlap):
            chunks.append(Chunk(page=page_no, chunk_index=len(chunks), text=" ".join(w)))
    return chunks

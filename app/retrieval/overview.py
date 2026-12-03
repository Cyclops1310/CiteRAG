"""CORE — whole-document questions ("what is this PDF about?", "summarize the document").

Top-k similarity search can't serve these: the question has no topic words to match, and
no single chunk contains the answer. Measured on a 17-page PDF, "what is pdf about?" had
top cosine 0.520 while the off-topic "best laptop to buy" had 0.522, so no similarity
threshold separates them.

Instead we detect the intent and give the LLM a spread of the document: first chunk,
last chunk, and evenly spaced ones between. With several documents: the first chunk of each.

Detection is a regex on the WHOLE question (fullmatch), so "summarize the attendance
rules" or "what problem does this paper address" still go through normal retrieval.
Unusual phrasings ("tell me more abouth this pdf and name to whom it belong") miss that regex.
If they at least mention the document (mentions_document), the caller mixes a small spread,
which includes the title page, with the normal search results.
"""
import re

from psycopg_pool import ConnectionPool

from app.cache.exact import normalize_question
from app.retrieval.types import Hit, row_to_hit

_DOC = (
    r"(?:(?:the|this|that|my|your|these|those)\s+)?(?:(?:uploaded|attached|whole|entire)\s+)?"
    r"(?:pdf|document|doc|paper|file|report|presentation|ppt|slide)s?"
)
_THING = rf"(?:{_DOC}|it|this)"
_OVERVIEW_RE = re.compile(
    r"(?:(?:please|can you|could you)\s+)*(?:"
    rf"what(?:'s| is| are|s)?\s+{_THING}\s+(?:all\s+)?about"
    rf"|what(?:'s| is|s)?\s+(?:in|inside)\s+{_DOC}"
    rf"|what (?:does|do|did)\s+{_DOC}\s+(?:talk about|cover|say|contain|describe|discuss)"
    rf"|what(?:'s| is|s)?\s+the\s+(?:main\s+)?(?:topic|subject|title|purpose|idea)\s+of\s+{_DOC}"
    rf"|(?:summari[sz]e|explain|describe)\s+{_THING}"
    rf"|(?:give (?:me )?)?(?:an?\s+|the\s+)?(?:(?:short|brief|quick)\s+)?(?:summary|overview)(?:\s+of\s+{_DOC})?"
    rf"|tell me about\s+{_DOC}"
    rf"|who wrote\s+{_DOC}"
    rf"|who (?:is|are) the authors?(?:\s+of\s+{_DOC})?"
    r")(?:\s+please)?"
)

_MENTION_RE = re.compile(
    r"\bpdfs?\b|\b(?:this|the|that|my|your|uploaded|attached)\s+(?:document|doc|paper|file|report|presentation|ppt)s?\b"
)


def mentions_document(question: str) -> bool:
    return _MENTION_RE.search(normalize_question(question)) is not None


def is_overview_question(question: str) -> bool:
    return _OVERVIEW_RE.fullmatch(normalize_question(question)) is not None


def spread(n: int, k: int) -> list[int]:
    """At most k (>= 2) indexes evenly spaced over range(n), including first and last."""
    if n <= k:
        return list(range(n))
    return [round(i * (n - 1) / (k - 1)) for i in range(k)]


def overview_chunks(pool: ConnectionPool, k: int = 8, doc_id: str | None = None) -> list[Hit]:
    cols = "id, doc_id, doc_title, page, chunk_index, text, 1.0"
    with pool.connection() as conn:
        firsts = conn.execute(
            f"SELECT {cols} FROM chunks WHERE chunk_index = 0 AND (%(doc)s::text IS NULL OR doc_id = %(doc)s) "
            "ORDER BY doc_id LIMIT %(k)s",
            {"doc": doc_id, "k": k},
        ).fetchall()
        if len(firsts) != 1:
            return [row_to_hit(r) for r in firsts]
        doc_id = firsts[0][1]
        n = conn.execute("SELECT count(*) FROM chunks WHERE doc_id = %s", (doc_id,)).fetchone()[0]
        rows = conn.execute(
            f"SELECT {cols} FROM chunks WHERE doc_id = %s AND chunk_index = ANY(%s) ORDER BY chunk_index",
            (doc_id, spread(n, k)),
        ).fetchall()
    return [row_to_hit(r) for r in rows]


def title_chunk(pool: ConnectionPool, doc_id: str | None = None) -> list[Hit]:
    """First chunk of the document in scope, or [] when several are. It says what the document
    is and whose it is, so "whom it belongs" works though it shares no words with the text.
    Costs at most one chunk of context per question."""
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT id, doc_id, doc_title, page, chunk_index, text, 1.0 FROM chunks "
            "WHERE chunk_index = 0 AND (%(doc)s::text IS NULL OR doc_id = %(doc)s) LIMIT 2",
            {"doc": doc_id},
        ).fetchall()
    return [row_to_hit(rows[0])] if len(rows) == 1 else []

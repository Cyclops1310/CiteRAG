"""CORE — keyword search with Postgres full-text search.

plainto_tsquery('english', q) stems words, drops stop words, and ANDs the terms
('attend' & 'minimum' & 'percent'). A natural-language question almost never has ALL
its words in one chunk, so AND returns nothing. We rewrite & -> | (OR) and let
ts_rank_cd (cover density: rewards matched terms that sit close together) order results.

This is what catches exact tokens embeddings blur: course codes (15B11CI111),
section numbers, acronyms (CGPA, SGPA).
"""
from psycopg_pool import ConnectionPool

from app.retrieval.types import Hit, row_to_hit


def keyword_search(pool: ConnectionPool, query: str, k: int, doc_id: str | None = None) -> list[Hit]:
    with pool.connection() as conn:
        rows = conn.execute(
            """
            WITH q AS (
                SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS tsq
            )
            SELECT c.id, c.doc_id, c.doc_title, c.page, c.chunk_index, c.text,
                   ts_rank_cd(c.tsv, q.tsq) AS score
            FROM chunks c, q
            WHERE q.tsq::text <> '' AND c.tsv @@ q.tsq
              AND (%(doc)s::text IS NULL OR c.doc_id = %(doc)s)
            ORDER BY score DESC, c.id
            LIMIT %(k)s
            """,
            {"q": query, "k": k, "doc": doc_id},
        ).fetchall()
    return [row_to_hit(r) for r in rows]

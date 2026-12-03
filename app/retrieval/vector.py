"""CORE — vector search with pgvector.

`<=>` is cosine DISTANCE (1 - cosine similarity). We ORDER BY the distance expression
itself (not by the computed score) so Postgres can use the HNSW index. HNSW is
approximate: recall vs speed is controlled by hnsw.ef_search (default 40), which must be
>= k or you silently get fewer than k results.

Limited to one document we skip HNSW: the index finds its ~40 nearest chunks across ALL
documents first and filters afterwards, so it could return few or none from the chosen one.
The MATERIALIZED CTE selects that document's chunks first, then ranks them exactly. One
document is at most a few thousand chunks, so an exact scan is cheap.
"""
import numpy as np
from psycopg_pool import ConnectionPool

from app.db import to_vector
from app.retrieval.types import Hit, row_to_hit


def vector_search(pool: ConnectionPool, query_vec: np.ndarray, k: int, doc_id: str | None = None) -> list[Hit]:
    qv = to_vector(query_vec)
    scope, table = ("WITH d AS MATERIALIZED (SELECT * FROM chunks WHERE doc_id = %(doc)s)", "d") if doc_id else ("", "chunks")
    with pool.connection() as conn:
        conn.execute(f"SET hnsw.ef_search = {max(40, int(k))}")
        rows = conn.execute(
            f"""
            {scope}
            SELECT id, doc_id, doc_title, page, chunk_index, text,
                   1 - (embedding <=> %(q)s::vector) AS score
            FROM {table}
            ORDER BY embedding <=> %(q)s::vector
            LIMIT %(k)s
            """,
            {"q": qv, "k": k, "doc": doc_id},
        ).fetchall()
    return [row_to_hit(r) for r in rows]

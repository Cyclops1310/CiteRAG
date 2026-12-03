"""CORE — semantic cache in pgvector.

"What's the min attendance?" and "minimum attendance required?" are different strings
(exact cache misses) but near-identical embeddings. If the nearest cached question has
cosine similarity >= threshold, we return its answer without retrieval or an LLM call.

The danger is a FALSE HIT: "attendance for B.Tech" vs "attendance for M.Tech" can score
0.97 yet need different answers. So the threshold is set high (0.95) and must be tuned
on a replay set that counts false hits (eval/replay_cache.py), not just hit rate.
Entries expire (expires_at) and the table is truncated whenever documents change.
"""
import json

import numpy as np
from psycopg_pool import ConnectionPool

from app.db import to_vector


class SemanticCache:
    def __init__(self, pool: ConnectionPool, model: str, threshold: float, ttl_s: int):
        self.pool, self.model, self.threshold, self.ttl_s = pool, model, threshold, ttl_s

    def get(self, query_vec: np.ndarray, doc_id: str | None = None) -> dict | None:
        with self.pool.connection() as conn:
            row = conn.execute(
                """
                SELECT question, answer, sources, 1 - (embedding <=> %(q)s::vector) AS sim
                FROM semantic_cache
                WHERE expires_at > now() AND model = %(model)s AND doc_id = %(doc)s
                ORDER BY embedding <=> %(q)s::vector
                LIMIT 1
                """,
                {"q": to_vector(query_vec), "model": self.model, "doc": doc_id or ""},
            ).fetchone()
        if row is None or row[3] < self.threshold:
            return None
        return {"question": row[0], "answer": row[1], "sources": row[2], "similarity": float(row[3])}

    def set(self, question: str, query_vec: np.ndarray, answer: str, sources: list[dict], doc_id: str | None = None) -> None:
        with self.pool.connection() as conn:
            conn.execute("DELETE FROM semantic_cache WHERE expires_at <= now()")  # lazy cleanup
            conn.execute(
                "INSERT INTO semantic_cache (question, embedding, answer, sources, model, doc_id, expires_at) "
                "VALUES (%s, %s::vector, %s, %s::jsonb, %s, %s, now() + make_interval(secs => %s))",
                (question, to_vector(query_vec), answer, json.dumps(sources), self.model, doc_id or "", self.ttl_s),
            )

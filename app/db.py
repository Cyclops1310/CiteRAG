"""Postgres connection pool + small helpers."""
from typing import Sequence

from psycopg_pool import ConnectionPool


def make_pool(database_url: str, max_size: int = 10) -> ConnectionPool:
    pool = ConnectionPool(database_url, min_size=1, max_size=max_size, open=False)
    pool.open(wait=True, timeout=30)
    return pool


def to_vector(values: Sequence[float]) -> str:
    """pgvector accepts the text form '[0.1,0.2,...]'; cast with ::vector in SQL.
    This avoids a dependency on the pgvector Python package."""
    return "[" + ",".join(f"{float(v):.7g}" for v in values) + "]"

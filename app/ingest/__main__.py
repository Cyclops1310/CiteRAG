"""CLI: python -m app.ingest [folder]   (default: data/pdfs)"""
import logging
import sys
from pathlib import Path

import redis

from app.cache.exact import bump_index_version
from app.config import Settings
from app.db import make_pool
from app.embeddings import BgeEmbedder
from app.ingest.pipeline import ingest_dir
from app.migrate import migrate


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = Settings()
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/pdfs")
    migrate(s.database_url)
    with make_pool(s.database_url) as pool:
        results = ingest_dir(pool, BgeEmbedder(s.embed_model), folder, s.chunk_size_words, s.chunk_overlap_words)
    if any(r.status in ("inserted", "updated") for r in results):
        bump_index_version(redis.Redis.from_url(s.redis_url))  # invalidates exact-cache keys
    counts: dict[str, int] = {}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    print(f"{len(results)} files: {counts}, {sum(r.chunks for r in results)} chunks written")


if __name__ == "__main__":
    main()

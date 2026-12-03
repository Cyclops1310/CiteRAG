"""Everything the request path needs, built once at startup and injectable in tests."""
import hashlib
from dataclasses import dataclass

import redis
from psycopg_pool import ConnectionPool

from app.cache.exact import ExactCache
from app.cache.semantic import SemanticCache
from app.config import Settings
from app.db import make_pool
from app.embeddings import BgeEmbedder, Embedder
from app.generation.prompt import SYSTEM_PROMPT
from app.llm import LLMClient, make_llm
from app.ratelimit import FixedWindowRateLimiter, RateLimiter
from app.retrieval.rerank import CrossEncoderReranker, Reranker


@dataclass
class Services:
    settings: Settings
    pool: ConnectionPool
    redis: redis.Redis
    embedder: Embedder
    llm: LLMClient
    reranker: Reranker | None
    exact_cache: ExactCache
    semantic_cache: SemanticCache
    rate_limiter: RateLimiter


def build_services(
    s: Settings,
    *,
    pool: ConnectionPool | None = None,
    redis_client: redis.Redis | None = None,
    embedder: Embedder | None = None,
    llm: LLMClient | None = None,
    reranker: Reranker | None = None,
) -> Services:
    pool = pool or make_pool(s.database_url)
    r = redis_client or redis.Redis.from_url(s.redis_url, socket_timeout=2)
    llm = llm or make_llm(s)
    if reranker is None and s.use_reranker:
        reranker = CrossEncoderReranker(s.rerank_model)
    # Changing the prompt or retrieval settings must not keep serving answers made with the old ones.
    config = f"{SYSTEM_PROMPT}|{s.top_k}|{s.min_context_score}|{s.candidates}|{reranker is not None}"
    cache_tag = f"{llm.model}:{hashlib.sha256(config.encode()).hexdigest()[:8]}"
    return Services(
        settings=s,
        pool=pool,
        redis=r,
        embedder=embedder or BgeEmbedder(s.embed_model),
        llm=llm,
        reranker=reranker,
        exact_cache=ExactCache(r, cache_tag, s.cache_ttl_s),
        semantic_cache=SemanticCache(pool, cache_tag, s.semantic_cache_threshold, s.cache_ttl_s),
        rate_limiter=FixedWindowRateLimiter(r, s.rate_limit_per_min, 60),
    )

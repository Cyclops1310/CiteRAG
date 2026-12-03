"""All settings come from environment variables (see .env.example)."""
import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Tiny .env loader so we don't need python-dotenv. Real env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.split(" #", 1)[0].split("\t#", 1)[0]  # strip inline comments
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "postgresql://rag:rag@localhost:5433/rag"))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))

    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openai_compat"))
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "openai/gpt-oss-20b"))
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "20")))
    llm_max_tokens: int = field(default_factory=lambda: int(_env("LLM_MAX_TOKENS", "1500")))
    llm_price_in_per_m: float = field(default_factory=lambda: float(_env("LLM_PRICE_IN_PER_M", "0")))
    llm_price_out_per_m: float = field(default_factory=lambda: float(_env("LLM_PRICE_OUT_PER_M", "0")))

    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "BAAI/bge-reranker-base"))
    use_reranker: bool = field(default_factory=lambda: _env("USE_RERANKER", "false").lower() == "true")

    chunk_size_words: int = field(default_factory=lambda: int(_env("CHUNK_SIZE_WORDS", "200")))
    chunk_overlap_words: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP_WORDS", "40")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "8")))
    candidates: int = field(default_factory=lambda: int(_env("CANDIDATES", "20")))
    # Cheap pre-filter only: below this we skip the LLM call. Short in-document questions score as low as
    # ~0.47 and off-topic ones as high as ~0.52, so the LLM makes the real decision (see prompt.py).
    min_context_score: float = field(default_factory=lambda: float(_env("MIN_CONTEXT_SCORE", "0.35")))

    # Off by default: on a public deployment anyone could add or delete documents.
    enable_uploads: bool = field(default_factory=lambda: _env("ENABLE_UPLOADS", "false").lower() == "true")
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "20")))
    max_upload_pages: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_PAGES", "300")))

    cache_ttl_s: int = field(default_factory=lambda: int(_env("CACHE_TTL_S", "86400")))
    semantic_cache_threshold: float = field(default_factory=lambda: float(_env("SEMANTIC_CACHE_THRESHOLD", "0.95")))
    rate_limit_per_min: int = field(default_factory=lambda: int(_env("RATE_LIMIT_PER_MIN", "10")))
    trust_proxy: bool = field(default_factory=lambda: _env("TRUST_PROXY", "false").lower() == "true")
    # Salt for hashing client IPs into anonymous unique-user counts. Set a random value in prod.
    usage_salt: str = field(default_factory=lambda: _env("USAGE_SALT", "dev-salt"))


EMBED_DIM = 384  # bge-small-en-v1.5
IDK_ANSWER = "I don't know based on the available documents."

"""Exact-match answer cache in Redis.

Key = hash of the NORMALIZED question + chosen document + LLM model + index version. Bumping the index
version on re-ingest makes every old key unreachable (they then expire by TTL), which is
cheaper and safer than scanning and deleting keys.
"""
import hashlib
import json
import re

import redis

INDEX_VERSION_KEY = "rag:index_version"


def normalize_question(q: str) -> str:
    q = re.sub(r"\s+", " ", q.lower()).strip()
    return q.rstrip("?!. ")


def bump_index_version(r: redis.Redis) -> int:
    return int(r.incr(INDEX_VERSION_KEY))


class ExactCache:
    def __init__(self, r: redis.Redis, model: str, ttl_s: int):
        self.r, self.model, self.ttl_s = r, model, ttl_s

    def _key(self, question: str, doc_id: str | None) -> str:
        version = self.r.get(INDEX_VERSION_KEY) or b"0"
        digest = hashlib.sha256(f"{doc_id or ''}\n{normalize_question(question)}".encode()).hexdigest()
        return f"rag:ans:v{version.decode()}:{self.model}:{digest}"

    def get(self, question: str, doc_id: str | None = None) -> dict | None:
        raw = self.r.get(self._key(question, doc_id))
        return json.loads(raw) if raw else None

    def set(self, question: str, answer: str, sources: list[dict], doc_id: str | None = None) -> None:
        self.r.set(self._key(question, doc_id), json.dumps({"answer": answer, "sources": sources}), ex=self.ttl_s)

"""Embedding models. Real: bge-small on CPU. Fake: deterministic hashing, for tests."""
import hashlib
import re
from typing import Protocol

import numpy as np

from app.config import EMBED_DIM

# bge models are trained with this instruction on the QUERY side only (not on passages).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class BgeEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy
        self.model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        # normalize -> unit vectors, so cosine similarity == dot product
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([BGE_QUERY_PREFIX + text], normalize_embeddings=True)[0]


class HashingEmbedder:
    """Bag-of-words hashed into EMBED_DIM buckets. Cosine similarity ~ word overlap.
    Fast and deterministic: used by tests and CI so they don't download a model."""

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(EMBED_DIM, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            vec[h % EMBED_DIM] += 1.0 if (h >> 64) % 2 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, EMBED_DIM), np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._one(text)

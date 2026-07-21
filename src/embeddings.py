"""Sentence-transformers embedding wrapper (fully local, no API calls)."""
from __future__ import annotations

from functools import lru_cache
from typing import List

import numpy as np

from .config import settings


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    # Imported lazily so modules that only need type hints / logic from this
    # file (e.g. retrieval fusion unit tests) don't require torch installed.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.embedding_model
        self.model = _load_model(self.model_name)

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 50,
            normalize_embeddings=True,
        )

    def embed_query(self, query: str) -> np.ndarray:
        return self.model.encode([query], normalize_embeddings=True)[0]

"""HuggingFace sentence-transformers embeddings, wrapped by LangChain."""
from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from .config import settings


@lru_cache(maxsize=2)
def get_embeddings(model_name: str | None = None) -> HuggingFaceEmbeddings:
    """Cached LangChain embeddings object (loads the model once per process)."""
    return HuggingFaceEmbeddings(
        model_name=model_name or settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )

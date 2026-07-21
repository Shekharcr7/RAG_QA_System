"""Thin wrapper around ChromaDB for persisting and querying chunk embeddings."""
from __future__ import annotations

from typing import List

import numpy as np

from .config import settings
from .ingest import Chunk


class VectorStore:
    def __init__(self, persist_dir: str | None = None, collection_name: str | None = None):
        import chromadb  # lazy import: keeps this module light for unit testing
        self.client = chromadb.PersistentClient(path=persist_dir or settings.chroma_persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name or settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "page": c.page} for c in chunks],
        )

    def query(self, query_embedding: np.ndarray, top_k: int = 10) -> List[dict]:
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
        )
        out = []
        for i in range(len(results["ids"][0])):
            out.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "source": results["metadatas"][0][i]["source"],
                "page": results["metadatas"][0][i]["page"],
                "distance": results["distances"][0][i],
            })
        return out

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name, metadata={"hnsw:space": "cosine"}
        )

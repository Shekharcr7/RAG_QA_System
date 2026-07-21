"""Orchestrates ingestion -> embedding -> indexing -> retrieval -> generation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List

from .config import settings
from .embeddings import Embedder
from .generation import generate_answer
from .ingest import Chunk, ingest_directory
from .retrieval import HybridRetriever, RetrievedChunk
from .vectorstore import VectorStore


@dataclass
class RAGResult:
    query: str
    answer: str
    sources: List[RetrievedChunk] = field(default_factory=list)
    retrieval_latency_s: float = 0.0
    generation_latency_s: float = 0.0

    @property
    def total_latency_s(self) -> float:
        return self.retrieval_latency_s + self.generation_latency_s


class RAGPipeline:
    def __init__(self):
        self.embedder = Embedder()
        self.vector_store = VectorStore()
        self.chunks: List[Chunk] = []
        self.retriever: HybridRetriever | None = None

    def build_index(self, data_dir: str = "data", reset: bool = False) -> int:
        """Ingest all documents in data_dir, embed them, and index them."""
        if reset:
            self.vector_store.reset()

        self.chunks = ingest_directory(data_dir)
        if not self.chunks:
            raise ValueError(
                f"No .pdf/.txt/.md files found in '{data_dir}'. Add documents there first."
            )

        texts = [c.text for c in self.chunks]
        embeddings = self.embedder.embed_texts(texts)
        self.vector_store.add_chunks(self.chunks, embeddings)
        self.retriever = HybridRetriever(self.chunks, self.vector_store, self.embedder)
        return len(self.chunks)

    def load_existing_index(self, data_dir: str = "data") -> int:
        """Rebuild the in-memory BM25 index over already-embedded docs.
        (Chroma persists to disk; BM25 needs the chunk texts, so we re-ingest
        the raw files, which is cheap and doesn't touch the embedding model.)"""
        self.chunks = ingest_directory(data_dir)
        self.retriever = HybridRetriever(self.chunks, self.vector_store, self.embedder)
        return self.vector_store.count()

    def ask(self, query: str, top_k: int | None = None) -> RAGResult:
        if self.retriever is None:
            raise RuntimeError("Index not built. Call build_index() or load_existing_index() first.")

        t0 = time.perf_counter()
        retrieved = self.retriever.retrieve(query, top_k=top_k)
        t1 = time.perf_counter()

        if not retrieved:
            return RAGResult(
                query=query,
                answer="No relevant context was found in the indexed documents.",
                retrieval_latency_s=t1 - t0,
            )

        answer = generate_answer(query, retrieved)
        t2 = time.perf_counter()

        return RAGResult(
            query=query,
            answer=answer,
            sources=retrieved,
            retrieval_latency_s=t1 - t0,
            generation_latency_s=t2 - t1,
        )

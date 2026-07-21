"""
Hybrid retrieval: combines sparse (BM25) and dense (embedding) search via
Reciprocal Rank Fusion, then optionally re-scores the fused candidates with
a cross-encoder for higher precision.

This exists because dense retrieval alone often misses exact keyword/entity
matches (product codes, names, numbers) that BM25 catches, while BM25 alone
misses paraphrases/synonyms that embeddings catch. Fusing both is a standard
way to get the best of each without picking one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from rank_bm25 import BM25Okapi

from .config import settings
from .embeddings import Embedder
from .ingest import Chunk
from .vectorstore import VectorStore


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source: str
    page: int
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


class HybridRetriever:
    def __init__(self, chunks: List[Chunk], vector_store: VectorStore, embedder: Embedder):
        self.chunks = chunks
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.vector_store = vector_store
        self.embedder = embedder
        self._bm25 = BM25Okapi([_tokenize(c.text) for c in chunks]) if chunks else None
        self._reranker = None  # lazy-loaded

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(settings.reranker_model)
        return self._reranker

    def _dense_search(self, query: str, top_k: int) -> List[RetrievedChunk]:
        q_emb = self.embedder.embed_query(query)
        results = self.vector_store.query(q_emb, top_k=top_k)
        out = []
        for rank, r in enumerate(results, start=1):
            out.append(RetrievedChunk(
                chunk_id=r["chunk_id"], text=r["text"], source=r["source"],
                page=r["page"], score=1 - r["distance"], dense_rank=rank,
            ))
        return out

    def _bm25_search(self, query: str, top_k: int) -> List[RetrievedChunk]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        out = []
        for rank, idx in enumerate(ranked_idx, start=1):
            c = self.chunks[idx]
            out.append(RetrievedChunk(
                chunk_id=c.chunk_id, text=c.text, source=c.source,
                page=c.page, score=float(scores[idx]), bm25_rank=rank,
            ))
        return out

    def _reciprocal_rank_fusion(
        self, dense: List[RetrievedChunk], bm25: List[RetrievedChunk], k: int = 60
    ) -> List[RetrievedChunk]:
        fused: dict[str, RetrievedChunk] = {}
        for r in dense:
            fused[r.chunk_id] = r
            fused[r.chunk_id].score = 1.0 / (k + r.dense_rank)
        for r in bm25:
            if r.chunk_id in fused:
                fused[r.chunk_id].score += 1.0 / (k + r.bm25_rank)
                fused[r.chunk_id].bm25_rank = r.bm25_rank
            else:
                r.score = 1.0 / (k + r.bm25_rank)
                fused[r.chunk_id] = r
        return sorted(fused.values(), key=lambda r: r.score, reverse=True)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedChunk]:
        top_k = top_k or settings.top_k_final
        dense = self._dense_search(query, settings.top_k_dense)
        bm25 = self._bm25_search(query, settings.top_k_bm25)
        fused = self._reciprocal_rank_fusion(dense, bm25)

        if settings.use_reranker and fused:
            candidates = fused[: max(top_k * 3, 10)]
            reranker = self._get_reranker()
            pairs = [(query, c.text) for c in candidates]
            rerank_scores = reranker.predict(pairs)
            for c, s in zip(candidates, rerank_scores):
                c.score = float(s)
            candidates.sort(key=lambda c: c.score, reverse=True)
            return candidates[:top_k]

        return fused[:top_k]

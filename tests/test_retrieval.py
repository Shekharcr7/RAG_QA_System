import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ingest import Chunk
from src.retrieval import HybridRetriever, RetrievedChunk


class FakeVectorStore:
    """Returns a fixed dense ranking so we can test fusion logic in isolation."""
    def __init__(self, fixed_results):
        self.fixed_results = fixed_results

    def query(self, query_embedding, top_k=10):
        return self.fixed_results[:top_k]


class FakeEmbedder:
    def embed_query(self, query):
        return [0.0]


def make_chunks():
    return [
        Chunk(text="The cat sat on the mat.", source="a.txt", page=1, chunk_id="a1"),
        Chunk(text="Dogs are loyal animals.", source="a.txt", page=2, chunk_id="a2"),
        Chunk(text="Quantum computers use qubits.", source="b.txt", page=1, chunk_id="b1"),
        Chunk(text="Cats and dogs are common pets.", source="b.txt", page=2, chunk_id="b2"),
    ]


def test_bm25_search_finds_keyword_match():
    chunks = make_chunks()
    fake_vs = FakeVectorStore(fixed_results=[])
    retriever = HybridRetriever(chunks, fake_vs, FakeEmbedder())
    results = retriever._bm25_search("quantum qubits", top_k=2)
    assert results[0].chunk_id == "b1"


def test_reciprocal_rank_fusion_combines_both_signals():
    chunks = make_chunks()
    fake_vs = FakeVectorStore(fixed_results=[])
    retriever = HybridRetriever(chunks, fake_vs, FakeEmbedder())

    dense = [
        RetrievedChunk(chunk_id="a1", text="", source="a.txt", page=1, score=0.9, dense_rank=1),
        RetrievedChunk(chunk_id="b2", text="", source="b.txt", page=2, score=0.8, dense_rank=2),
    ]
    bm25 = [
        RetrievedChunk(chunk_id="b2", text="", source="b.txt", page=2, score=5.0, bm25_rank=1),
        RetrievedChunk(chunk_id="a2", text="", source="a.txt", page=2, score=3.0, bm25_rank=2),
    ]
    fused = retriever._reciprocal_rank_fusion(dense, bm25)
    # b2 appears in both lists, so it should be ranked first after fusion
    assert fused[0].chunk_id == "b2"
    assert len(fused) == 3  # a1, b2, a2 (union, deduplicated)


def test_empty_chunks_bm25_returns_empty():
    fake_vs = FakeVectorStore(fixed_results=[])
    retriever = HybridRetriever([], fake_vs, FakeEmbedder())
    assert retriever._bm25_search("anything", top_k=5) == []

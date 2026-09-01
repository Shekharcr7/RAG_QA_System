import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


def make_docs():
    return [
        Document(page_content="The cat sat on the mat.", metadata={"source": "a.txt", "page": 1, "chunk_id": "a1"}),
        Document(page_content="Dogs are loyal animals.", metadata={"source": "a.txt", "page": 2, "chunk_id": "a2"}),
        Document(page_content="Quantum computers use qubits.", metadata={"source": "b.txt", "page": 1, "chunk_id": "b1"}),
        Document(page_content="Cats and dogs are common household pets.", metadata={"source": "b.txt", "page": 2, "chunk_id": "b2"}),
    ]


def test_bm25_retriever_finds_keyword_match():
    docs = make_docs()
    # Lowercase, matching src.retriever's preprocess_func -- BM25Retriever's
    # own default preprocessing is case-sensitive and would miss this match.
    retriever = BM25Retriever.from_documents(
        docs, preprocess_func=lambda t: t.lower().split()
    )
    retriever.k = 2
    results = retriever.invoke("quantum qubits")
    assert results[0].metadata["chunk_id"] == "b1"


def test_ensemble_retriever_fuses_two_rankings_via_rrf():
    """EnsembleRetriever is LangChain's Reciprocal Rank Fusion implementation:
    a document ranked well by *both* sub-retrievers should be fused to the top."""
    docs = make_docs()

    lower_split = lambda t: t.lower().split()

    pets_retriever = BM25Retriever.from_documents(docs, preprocess_func=lower_split)
    pets_retriever.k = 4

    animals_retriever = BM25Retriever.from_documents(
        [d for d in docs if "cat" in d.page_content.lower() or "dog" in d.page_content.lower()],
        preprocess_func=lower_split,
    )
    animals_retriever.k = 4

    ensemble = EnsembleRetriever(
        retrievers=[pets_retriever, animals_retriever], weights=[0.5, 0.5], c=60
    )
    fused = ensemble.invoke("cats and dogs pets")
    fused_ids = [d.metadata["chunk_id"] for d in fused]

    assert "b2" in fused_ids  # mentions both cats and dogs -> should rank highly
    assert len(fused) == len(set(fused_ids))  # de-duplicated union

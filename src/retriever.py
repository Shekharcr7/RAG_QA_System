"""
Hybrid retrieval, built entirely from LangChain components.

  BM25Retriever (sparse)  ---\
                              >-- EnsembleRetriever  --(Reciprocal Rank Fusion)--> fused list
  Chroma .as_retriever()  ---/                                                        |
                                                                                        v
                                                        CrossEncoderReranker (ContextualCompressionRetriever)
                                                                                        |
                                                                                        v
                                                                                  top_k_final docs

`EnsembleRetriever` is LangChain's native implementation of Reciprocal Rank
Fusion: each sub-retriever's ranked list is combined with score
1 / (rank + c), summed across retrievers, and re-sorted. That's exactly RRF,
so no custom fusion code is needed here.
"""
from __future__ import annotations

from typing import List, Optional

from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from .config import settings


def _lowercase_tokenize(text: str) -> List[str]:
    """BM25Retriever's default preprocessing is case-sensitive, which silently
    misses matches like query 'quantum' vs document 'Quantum'. Lowercase first."""
    return text.lower().split()


def _build_bm25_retriever(documents: List[Document], top_k_bm25: int) -> BM25Retriever:
    retriever = BM25Retriever.from_documents(documents, preprocess_func=_lowercase_tokenize)
    retriever.k = top_k_bm25
    return retriever


def _build_dense_retriever(vectorstore: Chroma, top_k_dense: int):
    return vectorstore.as_retriever(search_kwargs={"k": top_k_dense})


def _build_reranker_retriever(base_retriever, top_k_final: int):
    cross_encoder = HuggingFaceCrossEncoder(model_name=settings.reranker_model)
    compressor = CrossEncoderReranker(model=cross_encoder, top_n=top_k_final)
    return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=base_retriever)


def build_hybrid_retriever(
    vectorstore: Chroma,
    documents: List[Document],
    top_k_dense: Optional[int] = None,
    top_k_bm25: Optional[int] = None,
    top_k_final: Optional[int] = None,
    use_reranker: Optional[bool] = None,
):
    """
    Returns a LangChain Runnable retriever: `.invoke(query) -> List[Document]`.

    Pipeline: BM25 + dense candidates -> RRF fusion (EnsembleRetriever) ->
    optional cross-encoder rerank -> truncate to top_k_final.
    """
    top_k_dense = top_k_dense or settings.top_k_dense
    top_k_bm25 = top_k_bm25 or settings.top_k_bm25
    top_k_final = top_k_final or settings.top_k_final
    use_reranker = settings.use_reranker if use_reranker is None else use_reranker

    bm25_retriever = _build_bm25_retriever(documents, top_k_bm25)
    dense_retriever = _build_dense_retriever(vectorstore, top_k_dense)

    # Reciprocal Rank Fusion of the sparse (BM25) and dense (embedding) rankings.
    fused_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5],
        c=settings.rrf_constant,
    )

    retriever = (
        _build_reranker_retriever(fused_retriever, top_k_final)
        if use_reranker
        else fused_retriever
    )

    # Belt-and-braces: make sure we never hand more than top_k_final chunks
    # downstream, whether or not the reranker already trimmed the list.
    return retriever | RunnableLambda(lambda docs: docs[:top_k_final])

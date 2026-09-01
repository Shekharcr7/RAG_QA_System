"""Orchestrates: uploaded files -> load/chunk -> embed -> index -> hybrid
retrieve (BM25 + dense + RRF + cross-encoder rerank) -> Ollama generation.

Every stage is a LangChain component; this module just wires them together
and tracks per-request latency.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.documents import Document

from .chain import build_generation_chain, format_docs
from .config import settings
from .document_loader import load_and_split_documents
from .embeddings import get_embeddings
from .llm import get_llm
from .retriever import build_hybrid_retriever
from .vectorstore import build_vectorstore


@dataclass
class RAGResult:
    query: str
    answer: str
    sources: List[Document] = field(default_factory=list)
    retrieval_latency_s: float = 0.0
    generation_latency_s: float = 0.0

    @property
    def total_latency_s(self) -> float:
        return self.retrieval_latency_s + self.generation_latency_s


class RAGPipeline:
    """Stateful pipeline for one uploaded document set + one chat model."""

    def __init__(self, llm_model: Optional[str] = None):
        self.embeddings = get_embeddings()
        self.llm = get_llm(llm_model)
        self.generation_chain = build_generation_chain(self.llm)

        self.vectorstore = None
        self.documents: List[Document] = []
        self.retriever = None
        self._top_k_final = settings.top_k_final

    def build_index_from_files(self, file_paths: List[str], reset: bool = True) -> int:
        """Load + chunk the user's uploaded files, embed them, and index them."""
        self.documents = load_and_split_documents(file_paths)
        if not self.documents:
            raise ValueError(
                "No supported documents were found. Please upload .pdf, .txt, or .md files."
            )

        self.vectorstore = build_vectorstore(self.documents, self.embeddings, reset=reset)
        self._rebuild_retriever(self._top_k_final)
        return len(self.documents)

    def _rebuild_retriever(self, top_k_final: int) -> None:
        self._top_k_final = top_k_final
        self.retriever = build_hybrid_retriever(
            self.vectorstore, self.documents, top_k_final=top_k_final
        )

    def ask(self, query: str, top_k: Optional[int] = None) -> RAGResult:
        if self.retriever is None:
            raise RuntimeError(
                "Index not built yet. Upload documents and build the index first."
            )
        if top_k and top_k != self._top_k_final:
            self._rebuild_retriever(top_k)

        t0 = time.perf_counter()
        docs = self.retriever.invoke(query)
        t1 = time.perf_counter()

        if not docs:
            return RAGResult(
                query=query,
                answer="No relevant context was found in the indexed documents.",
                retrieval_latency_s=t1 - t0,
            )

        answer = self.generation_chain.invoke(
            {"context": format_docs(docs), "question": query}
        )
        t2 = time.perf_counter()

        return RAGResult(
            query=query,
            answer=answer,
            sources=docs,
            retrieval_latency_s=t1 - t0,
            generation_latency_s=t2 - t1,
        )

"""ChromaDB vector store, built and queried entirely through langchain-chroma."""
from __future__ import annotations

from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .config import settings


def build_vectorstore(
    documents: List[Document],
    embeddings: Embeddings,
    persist_dir: str | None = None,
    collection_name: str | None = None,
    reset: bool = True,
) -> Chroma:
    """Embed `documents` and (re)build the persisted Chroma collection."""
    persist_dir = persist_dir or settings.chroma_persist_dir
    collection_name = collection_name or settings.collection_name

    if reset:
        try:
            Chroma(
                collection_name=collection_name,
                embedding_function=embeddings,
                persist_directory=persist_dir,
            ).delete_collection()
        except Exception:
            pass  # nothing to delete yet on first run

    ids = [doc.metadata.get("chunk_id") for doc in documents]
    use_ids = ids if all(ids) else None

    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir,
        ids=use_ids,
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_vectorstore(
    embeddings: Embeddings,
    persist_dir: str | None = None,
    collection_name: str | None = None,
) -> Chroma:
    """Reopen an already-persisted Chroma collection without re-embedding."""
    return Chroma(
        collection_name=collection_name or settings.collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir or settings.chroma_persist_dir,
    )

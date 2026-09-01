"""
Document ingestion for user-uploaded files, built entirely on LangChain.

Loading  -> langchain_community.document_loaders (PyPDFLoader / TextLoader)
Chunking -> langchain_text_splitters.RecursiveCharacterTextSplitter

No hand-rolled parsing or splitting logic: LangChain owns both steps so the
rest of the pipeline only ever deals in `langchain_core.documents.Document`
objects.
"""
from __future__ import annotations

import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md")


def _load_single_file(path: str) -> List[Document]:
    """Load one uploaded file into LangChain Documents (one per PDF page)."""
    ext = os.path.splitext(path)[1].lower()
    filename = os.path.basename(path)

    if ext == ".pdf":
        documents = PyPDFLoader(path).load()
        for doc in documents:
            # PyPDFLoader gives a 0-indexed "page"; normalize to 1-indexed
            # and store a clean filename so citations look like [file.pdf, p.3]
            doc.metadata["source"] = filename
            doc.metadata["page"] = doc.metadata.get("page", 0) + 1
    elif ext in (".txt", ".md"):
        documents = TextLoader(path, encoding="utf-8", autodetect_encoding=True).load()
        for doc in documents:
            doc.metadata["source"] = filename
            doc.metadata["page"] = 1
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return documents


def load_documents(file_paths: List[str]) -> List[Document]:
    """Load every supported uploaded file into a flat list of Documents."""
    documents: List[Document] = []
    for path in file_paths:
        ext = os.path.splitext(path)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue
        documents.extend(_load_single_file(path))
    return documents


def split_documents(
    documents: List[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """Chunk documents with LangChain's RecursiveCharacterTextSplitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    # Stable per-chunk id, used as the Chroma document id and for BM25/RRF bookkeeping.
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "doc")
        page = chunk.metadata.get("page", 1)
        chunk.metadata["chunk_id"] = f"{source}::p{page}::c{i}"

    return chunks


def load_and_split_documents(
    file_paths: List[str],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """Convenience wrapper: load uploaded files, then chunk them."""
    documents = load_documents(file_paths)
    return split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

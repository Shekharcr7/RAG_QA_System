"""
Document ingestion: load PDFs (or .txt) and split them into overlapping,
semantically-reasonable chunks.

A hand-rolled recursive splitter is used instead of pulling in a framework:
it tries to break on paragraph boundaries first, then sentences, then words,
so chunks stay coherent instead of cutting mid-sentence.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List

from pypdf import PdfReader
from tqdm import tqdm

from .config import settings


@dataclass
class Chunk:
    text: str
    source: str          # filename
    page: int             # 1-indexed page number (best-effort for PDFs)
    chunk_id: str = ""
    metadata: dict = field(default_factory=dict)


def load_pdf(path: str) -> List[tuple[str, int]]:
    """Returns list of (page_text, page_number) for a PDF file."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+\n", "\n", text).strip()
        if text:
            pages.append((text, i))
    return pages


def load_txt(path: str) -> List[tuple[str, int]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [(f.read(), 1)]


def _split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Recursive splitter: paragraph -> sentence -> word, with overlap."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    separators = ["\n\n", "\n", ". ", " "]

    def split_on(sep: str, s: str) -> List[str]:
        parts = s.split(sep)
        return [p + sep if i < len(parts) - 1 else p for i, p in enumerate(parts)]

    def recursive_split(s: str, seps: List[str]) -> List[str]:
        if len(s) <= chunk_size:
            return [s] if s.strip() else []
        if not seps:
            # hard cut as last resort
            return [s[i:i + chunk_size] for i in range(0, len(s), chunk_size)]

        sep, rest_seps = seps[0], seps[1:]
        pieces = split_on(sep, s)
        chunks, current = [], ""
        for piece in pieces:
            if len(current) + len(piece) <= chunk_size:
                current += piece
            else:
                if current.strip():
                    chunks.extend(recursive_split(current, rest_seps) if len(current) > chunk_size else [current])
                current = piece
        if current.strip():
            chunks.extend(recursive_split(current, rest_seps) if len(current) > chunk_size else [current])
        return chunks

    raw_chunks = recursive_split(text, separators)

    # add overlap between consecutive chunks
    overlapped = []
    for i, c in enumerate(raw_chunks):
        if i == 0 or overlap <= 0:
            overlapped.append(c)
        else:
            prev_tail = raw_chunks[i - 1][-overlap:]
            overlapped.append(prev_tail + c)
    return [c.strip() for c in overlapped if c.strip()]


def ingest_file(path: str, chunk_size: int | None = None, overlap: int | None = None) -> List[Chunk]:
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    filename = os.path.basename(path)
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        pages = load_pdf(path)
    elif ext in (".txt", ".md"):
        pages = load_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    chunks: List[Chunk] = []
    for page_text, page_num in pages:
        for j, piece in enumerate(_split_text(page_text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    text=piece,
                    source=filename,
                    page=page_num,
                    chunk_id=f"{filename}::p{page_num}::c{j}",
                )
            )
    return chunks


def ingest_directory(dir_path: str) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    files = [f for f in os.listdir(dir_path) if f.lower().endswith((".pdf", ".txt", ".md"))]
    for fname in tqdm(files, desc="Ingesting documents"):
        all_chunks.extend(ingest_file(os.path.join(dir_path, fname)))
    return all_chunks

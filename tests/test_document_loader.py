import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.document_loader import load_and_split_documents, split_documents
from langchain_core.documents import Document


def test_split_documents_respects_chunk_size():
    long_text = "word " * 500  # 2500 chars
    doc = Document(page_content=long_text, metadata={"source": "a.txt", "page": 1})
    chunks = split_documents([doc], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 220 for c in chunks)  # allow overlap slack


def test_split_documents_short_text_returns_single_chunk():
    text = "This is a short sentence."
    doc = Document(page_content=text, metadata={"source": "a.txt", "page": 1})
    chunks = split_documents([doc], chunk_size=800, chunk_overlap=120)
    assert len(chunks) == 1
    assert chunks[0].page_content == text


def test_split_documents_assigns_chunk_ids():
    text = "Hello world. " * 100
    doc = Document(page_content=text, metadata={"source": "sample.txt", "page": 1})
    chunks = split_documents([doc], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "sample.txt" for c in chunks)
    assert chunks[0].metadata["chunk_id"] == "sample.txt::p1::c0"


def test_load_and_split_txt_file(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Hello world. " * 100)
    chunks = load_and_split_documents([str(f)], chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "sample.txt" for c in chunks)


def test_load_and_split_ignores_unsupported_extension(tmp_path):
    f = tmp_path / "sample.docx"
    f.write_text("this should be skipped")
    chunks = load_and_split_documents([str(f)])
    assert chunks == []

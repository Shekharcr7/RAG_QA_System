import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ingest import _split_text, ingest_file


def test_split_text_respects_chunk_size():
    text = "word " * 500  # 2500 chars
    chunks = _split_text(text, chunk_size=200, overlap=20)
    assert all(len(c) <= 220 for c in chunks)  # allow slight overlap slack
    assert len(chunks) > 1


def test_split_text_short_text_returns_single_chunk():
    text = "This is a short sentence."
    chunks = _split_text(text, chunk_size=800, overlap=120)
    assert chunks == [text]


def test_split_text_empty_returns_empty():
    assert _split_text("", chunk_size=800, overlap=120) == []
    assert _split_text("   ", chunk_size=800, overlap=120) == []


def test_split_text_creates_overlap():
    text = "Paragraph one here.\n\n" + ("Paragraph two content word. " * 40)
    chunks = _split_text(text, chunk_size=200, overlap=50)
    assert len(chunks) >= 2
    # second chunk should start with tail of the first (the overlap)
    assert chunks[1][:20] in chunks[0][-60:] or len(chunks[0]) < 60


def test_ingest_txt_file(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("Hello world. " * 100)
    chunks = ingest_file(str(f), chunk_size=200, overlap=20)
    assert len(chunks) > 1
    assert all(c.source == "sample.txt" for c in chunks)
    assert chunks[0].chunk_id.startswith("sample.txt::p1::c0")

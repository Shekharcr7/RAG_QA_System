"""
FastAPI service exposing the LangChain-based RAG pipeline as an HTTP API.

Run with:  uvicorn api:app --reload
Docs at:   http://localhost:8000/docs

There is no pre-indexed `data/` folder: call POST /index with the documents
you want to search (multipart file upload) before calling POST /ask.
"""
import os
import shutil
import tempfile
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from src.pipeline import RAGPipeline

app = FastAPI(title="RAG Q&A API (LangChain)")

pipeline: Optional[RAGPipeline] = None


@app.post("/index")
async def build_index(
    files: List[UploadFile] = File(..., description="PDF, TXT, or MD files to index"),
    llm_model: str = Form("llama3.2"),
):
    """Upload one or more documents and (re)build the RAG index from them."""
    global pipeline
    tmp_dir = tempfile.mkdtemp()
    file_paths = []
    try:
        for f in files:
            path = os.path.join(tmp_dir, f.filename)
            with open(path, "wb") as out:
                shutil.copyfileobj(f.file, out)
            file_paths.append(path)

        pipeline = RAGPipeline(llm_model=llm_model)
        n_chunks = pipeline.build_index_from_files(file_paths, reset=True)
        return {
            "status": "ok",
            "files_indexed": len(file_paths),
            "chunks_indexed": n_chunks,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class AskRequest(BaseModel):
    query: str
    top_k: Optional[int] = None


class SourceOut(BaseModel):
    source: str
    page: int
    text: str


class AskResponse(BaseModel):
    query: str
    answer: str
    sources: List[SourceOut]
    retrieval_latency_s: float
    generation_latency_s: float


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if pipeline is None or pipeline.retriever is None:
        raise HTTPException(
            status_code=400,
            detail="Index not built yet. Call POST /index with document uploads first.",
        )
    result = pipeline.ask(req.query, top_k=req.top_k)
    return AskResponse(
        query=result.query,
        answer=result.answer,
        sources=[
            SourceOut(
                source=s.metadata.get("source", "unknown"),
                page=s.metadata.get("page", 0),
                text=s.page_content,
            )
            for s in result.sources
        ],
        retrieval_latency_s=result.retrieval_latency_s,
        generation_latency_s=result.generation_latency_s,
    )


@app.get("/health")
def health():
    return {"status": "ok", "indexed": pipeline is not None and pipeline.retriever is not None}

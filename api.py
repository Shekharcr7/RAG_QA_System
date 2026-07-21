"""
FastAPI service exposing the RAG pipeline as an HTTP API.

Run with:  uvicorn api:app --reload
Docs at:   http://localhost:8000/docs
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.rag_pipeline import RAGPipeline

pipeline: RAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = RAGPipeline()
    try:
        pipeline.build_index("data", reset=True)
    except ValueError:
        pass  # allow startup with an empty data/ dir; call /index later
    yield


app = FastAPI(title="RAG Q&A API", lifespan=lifespan)


class AskRequest(BaseModel):
    query: str
    top_k: int | None = None


class SourceOut(BaseModel):
    source: str
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    query: str
    answer: str
    sources: list[SourceOut]
    retrieval_latency_s: float
    generation_latency_s: float


@app.post("/index")
def rebuild_index(data_dir: str = "data"):
    n = pipeline.build_index(data_dir, reset=True)
    return {"status": "ok", "chunks_indexed": n}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if pipeline is None or pipeline.retriever is None:
        raise HTTPException(status_code=400, detail="Index not built yet. Call POST /index first.")
    result = pipeline.ask(req.query, top_k=req.top_k)
    return AskResponse(
        query=result.query,
        answer=result.answer,
        sources=[
            SourceOut(source=s.source, page=s.page, score=s.score, text=s.text)
            for s in result.sources
        ],
        retrieval_latency_s=result.retrieval_latency_s,
        generation_latency_s=result.generation_latency_s,
    )


@app.get("/health")
def health():
    return {"status": "ok", "indexed": pipeline is not None and pipeline.retriever is not None}

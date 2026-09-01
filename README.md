# RAG Q&A System — LangChain Edition

A retrieval-augmented generation (RAG) question-answering system built entirely on LangChain. Upload PDF, TXT, or Markdown documents, and ask questions answered strictly from their content — with inline source citations, hybrid search, and a local LLM (no API keys required).

## Features

- **Document ingestion** — PDF/TXT/MD loading via LangChain document loaders and chunking via `RecursiveCharacterTextSplitter`.
- **Hybrid retrieval** — combines sparse (`BM25Retriever`) and dense (`Chroma` vector) search, fused with Reciprocal Rank Fusion via LangChain's `EnsembleRetriever`.
- **Cross-encoder reranking** — optional reranking step (`CrossEncoderReranker`) to reorder fused candidates before final truncation to top-K.
- **Grounded generation** — an LCEL prompt chain instructs the LLM to answer only from retrieved context and to cite sources inline as `[source, p.page]`.
- **Local LLM inference** — runs against a local [Ollama](https://ollama.com) server (`ChatOllama`), so no external API key is needed.
- **Two front ends** — a Streamlit web UI (`app.py`) and a FastAPI HTTP service (`api.py`).
- **Evaluation harness** — `src/evaluate.py` reports retrieval hit rate, precision@K, LLM-as-judge faithfulness scores, and latency against a labeled question set.

## Architecture

<img src="RAG_ARC.png" alt="Logo" >



## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) running locally, with a chat model pulled (e.g. `ollama pull llama3.2` or `ollama pull mistral`)

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
```

Then start Ollama and pull a model if you haven't already:

```bash
ollama serve
ollama pull llama3.2
ollama pull mistral
```

## Configuration

All settings are read from environment variables (`.env`, loaded via `python-dotenv`). See `.env.example` for the full list, including:

| Variable | Purpose | Default |
|---|---|---|
| `OLLAMA_HOST` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_LLM_MODEL` | Chat model used for generation | `llama3.2` |
| `EMBEDDING_MODEL` | HuggingFace embedding model | `BAAI/bge-small-en-v1.5` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Text splitter settings | `800` / `120` |
| `TOP_K_DENSE` / `TOP_K_BM25` / `TOP_K_FINAL` | Retrieval candidate counts | `10` / `10` / `5` |
| `RRF_CONSTANT` | Reciprocal Rank Fusion constant | `60` |
| `USE_RERANKER` / `RERANKER_MODEL` | Cross-encoder reranking toggle + model | `true` / `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `CHROMA_PERSIST_DIR` / `COLLECTION_NAME` | Vector store persistence | `./chroma_db` / `documents` |
| `MAX_UPLOAD_MB` | Upload size limit | `50` |

There is no pre-populated `data/` folder — documents are indexed from what you upload at runtime.

## Usage

### Streamlit UI

```bash
streamlit run app.py
```

Upload documents in the sidebar, click **Build / rebuild index**, then ask questions in the main panel. Each answer shows retrieval/generation latency and the source chunks used.

### FastAPI service

```bash
uvicorn api:app --reload
```

Interactive docs at `http://localhost:8000/docs`.

- `POST /index` — multipart file upload to (re)build the index; optional `llm_model` form field.
- `POST /ask` — `{"query": "...", "top_k": 5}` → answer, sources, and latency breakdown.
- `GET /health` — reports whether an index is currently built.

### Evaluation

```bash
python -m src.evaluate --eval-file eval/eval_questions.json data/report.pdf data/notes.txt
```

Indexes the given files, runs the questions in `eval/eval_questions.json` (each with `question` and `expected_sources`), and writes a summary (hit rate, precision@K, mean faithfulness, latency) plus per-case results to `eval/results.json`.

### Tests

```bash
pytest
```

## Project Structure

```
rag-qa-langchain/
├── app.py                    # Streamlit UI
├── api.py                    # FastAPI service
├── requirements.txt
├── .env.example
├── src/
│   ├── config.py              # Settings loaded from environment variables
│   ├── document_loader.py     # Load + chunk uploaded PDF/TXT/MD files
│   ├── embeddings.py          # HuggingFace embeddings wrapper
│   ├── vectorstore.py         # Chroma vector store build/load
│   ├── retriever.py           # Hybrid BM25 + dense retriever with RRF fusion and reranking
│   ├── llm.py                 # ChatOllama wrapper
│   ├── chain.py                # LCEL generation chain + citation-formatted context
│   ├── pipeline.py             # End-to-end orchestration (index -> retrieve -> generate)
│   └── evaluate.py             # Retrieval + faithfulness + latency evaluation harness
├── eval/
│   └── eval_questions.json     # Labeled questions for the evaluation harness
├── tests/
│   ├── test_document_loader.py
│   └── test_retriever.py
└── data/                       # Empty by default; populate at runtime via upload
```

## Tech Stack

LangChain (core, community, text-splitters), langchain-chroma, langchain-huggingface, langchain-ollama, ChromaDB, `rank-bm25`, `sentence-transformers`, `pypdf`, Streamlit, FastAPI, Uvicorn, Pydantic.
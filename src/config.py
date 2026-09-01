"""Central configuration, loaded from environment variables (.env)."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # Ollama (LLM served locally via `ollama serve`)
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    # Any locally-pulled Ollama model works, e.g. "llama3.2" or "mistral"
    ollama_llm_model: str = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")

    # Embeddings (HuggingFace sentence-transformers via langchain-huggingface)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    # Chunking (LangChain RecursiveCharacterTextSplitter)
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))

    # Retrieval
    top_k_dense: int = int(os.getenv("TOP_K_DENSE", "10"))
    top_k_bm25: int = int(os.getenv("TOP_K_BM25", "10"))
    top_k_final: int = int(os.getenv("TOP_K_FINAL", "5"))
    rrf_constant: int = int(os.getenv("RRF_CONSTANT", "60"))
    use_reranker: bool = _bool("USE_RERANKER", True)
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Storage
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
    collection_name: str = os.getenv("COLLECTION_NAME", "documents")

    # Uploads
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "50"))


settings = Settings()

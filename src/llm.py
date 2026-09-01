"""Local LLM access via a local Ollama server, wrapped by langchain-ollama.

Works with any model you've pulled locally, e.g.:
    ollama pull llama3.2
    ollama pull mistral
"""
from __future__ import annotations

from langchain_ollama import ChatOllama

from .config import settings


def get_llm(model_name: str | None = None, temperature: float = 0.1) -> ChatOllama:
    return ChatOllama(
        model=model_name or settings.ollama_llm_model,
        base_url=settings.ollama_host,
        temperature=temperature,
    )

"""LLM generation via a local Ollama server (no external API calls)."""
from __future__ import annotations

from typing import List

from .config import settings
from .retrieval import RetrievedChunk

SYSTEM_PROMPT = """You are a precise question-answering assistant. Answer the \
user's question using ONLY the information in the provided context chunks. \
Rules:
- If the context does not contain enough information to answer, say so explicitly \
  instead of guessing.
- Cite sources inline using the format [source, p.page] after each claim.
- Be concise and factual. Do not add information that isn't in the context.
"""


def build_context_block(chunks: List[RetrievedChunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[{c.source}, p.{c.page}]\n{c.text}")
    return "\n\n---\n\n".join(parts)


def generate_answer(query: str, chunks: List[RetrievedChunk], model: str | None = None) -> str:
    import ollama  # lazy import: keeps this module light for unit testing
    context = build_context_block(chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"

    client = ollama.Client(host=settings.ollama_host)
    response = client.chat(
        model=model or settings.ollama_llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.1},
    )
    return response["message"]["content"]

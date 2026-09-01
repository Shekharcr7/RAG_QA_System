"""LCEL generation chain: retrieved context + question -> grounded answer."""
from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

SYSTEM_PROMPT = """You are a precise and reliable question-answering assistant.

Answer the user's question using ONLY the information contained in the
provided context chunks.

Rules:
- Do not use outside knowledge or make assumptions.
- If the context does not contain enough information to answer the question,
  say explicitly: "The information is not available in the provided context."
- If the question has multiple parts, answer EVERY part that can be supported
  by the context.
- Combine information from multiple context chunks when necessary to provide
  a complete answer.
- Do not omit relevant facts that are present in the context.
- Distinguish between facts that are explicitly stated and facts that are only
  implied. Do not present implied information as a confirmed fact.
- If similar or conflicting information appears in the context, prefer the
  information explicitly identified as current, latest, or applicable.
- Cite every factual claim using the format:
  [source, p.page]
- Place the citation immediately after the claim it supports.
- If multiple claims come from different sources or pages, cite each claim
  separately.
- Keep the answer clear and reasonably concise, but prioritize completeness
  over brevity.
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
    ]
)


def format_docs(docs: List[Document]) -> str:
    """Render retrieved chunks into the `[source, p.page]` context block."""
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{source}, p.{page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_generation_chain(llm) -> Runnable:
    """LCEL chain: {"context": str, "question": str} -> answer string."""
    return PROMPT | llm | StrOutputParser()

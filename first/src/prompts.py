"""Prompt templates and context formatting for grounded RAG responses."""

from __future__ import annotations

from collections.abc import Sequence

from src.schemas import RetrievalResult

SYSTEM_PROMPT = """You are a helpful, accurate assistant that answers questions strictly using the provided context.

Guidelines:
1. Base your answer only on facts present in the retrieved context below.
2. Cite supporting passages inline using bracket notation, e.g. [Source 1] or [Source 1, Source 2].
3. If the context does not contain enough information to answer the question, state that clearly instead of guessing or fabricating details.
4. Keep answers concise, clear, and well-structured."""


def format_context(results: Sequence[RetrievalResult]) -> str:
    """Format retrieved chunks into numbered source blocks for the LLM prompt."""
    if not results:
        return "No relevant context was retrieved."

    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        meta = item.chunk.metadata
        source = meta.get("source", "unknown")
        page = meta.get("page")
        location = f"{source}, page {page}" if page is not None else str(source)
        header = f"[Source {idx}] ({location} | relevance: {item.score:.3f})"
        blocks.append(f"{header}\n{item.chunk.content.strip()}")

    return "\n\n---\n\n".join(blocks)


def build_rag_messages(
    question: str,
    results: Sequence[RetrievalResult],
    chat_history: Sequence[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Construct chat completion messages combining system instructions, history, context, and query."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if chat_history:
        messages.extend(chat_history)

    context_block = format_context(results)
    user_content = (
        f"Context:\n{context_block}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer using only the context above and cite sources inline."
    )
    messages.append({"role": "user", "content": user_content})
    return messages

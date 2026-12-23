"""Recursive text chunking with configurable overlap and deterministic IDs."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from src.schemas import Chunk, Document

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


class RecursiveTextChunker:
    """Splits documents into overlapping chunks while preserving natural boundaries."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators)

    def chunk_documents(self, documents: Sequence[Document]) -> list[Chunk]:
        """Split a sequence of Documents into indexed Chunks."""
        all_chunks: list[Chunk] = []

        for doc in documents:
            texts = self.split_text(doc.content)
            total = len(texts)
            source = str(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page", "")

            for idx, text in enumerate(texts):
                chunk_id = self._build_chunk_id(source=source, page=str(page), index=idx, text=text)
                metadata = {
                    **doc.metadata,
                    "chunk_index": idx,
                    "total_chunks": total,
                    "char_count": len(text),
                }
                all_chunks.append(Chunk(chunk_id=chunk_id, content=text, metadata=metadata))

        return all_chunks

    def split_text(self, text: str) -> list[str]:
        """Split a raw text string into non-empty chunks."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        raw_pieces = self._recursive_split(cleaned, self.separators)
        return self._merge_pieces(raw_pieces)

    def _recursive_split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        separator = separators[0]
        remaining_separators = separators[1:]

        if separator == "":
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        parts = text.split(separator)
        if len(parts) == 1:
            return self._recursive_split(text, remaining_separators)

        pieces: list[str] = []
        for idx, part in enumerate(parts):
            piece = part + (separator if idx < len(parts) - 1 else "")
            if not piece:
                continue
            if len(piece) > self.chunk_size:
                pieces.extend(self._recursive_split(piece, remaining_separators))
            else:
                pieces.append(piece)
        return pieces

    def _merge_pieces(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""

        for piece in pieces:
            if not current:
                current = piece
                continue

            if len(current) + len(piece) <= self.chunk_size:
                current += piece
                continue

            finalized = current.strip()
            if finalized:
                chunks.append(finalized)

            overlap_tail = finalized[-self.chunk_overlap :] if self.chunk_overlap > 0 else ""
            candidate = overlap_tail + piece

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                # Fall back to no overlap when the incoming piece is already near chunk_size
                current = piece

        finalized = current.strip()
        if finalized:
            chunks.append(finalized)

        return chunks

    @staticmethod
    def _build_chunk_id(source: str, page: str, index: int, text: str) -> str:
        digest = hashlib.sha256(f"{source}|{page}|{index}|{text}".encode("utf-8")).hexdigest()[:16]
        return f"chunk_{index}_{digest}"

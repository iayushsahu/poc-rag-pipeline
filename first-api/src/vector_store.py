"""Vector store abstraction and PostgreSQL + pgvector implementation."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from src.logger import get_logger
from src.schemas import Chunk, RetrievalResult

logger = get_logger(__name__)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Ensure metadata dict is JSON-serializable for PostgreSQL JSONB."""
    return json.loads(json.dumps(metadata, default=str))


class VectorStore(ABC):
    """Abstract vector database interface for storing and querying chunk embeddings."""

    @abstractmethod
    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[list[float]]) -> None:
        """Insert or update chunks with their embedding vectors."""

    @abstractmethod
    def query(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievalResult]:
        """Return the top-k most similar chunks ordered by descending similarity score."""

    @abstractmethod
    def delete_by_source(self, source: str) -> None:
        """Remove all indexed chunks originating from the given source identifier."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored chunks."""

    @abstractmethod
    def reset(self) -> None:
        """Delete all stored chunks from the collection."""


class PgVectorStore(VectorStore):
    """PostgreSQL vector store backed by the pgvector extension (HNSW cosine similarity)."""

    def __init__(
        self,
        database_url: str,
        table_name: str = "rag_chunks",
        collection_name: str = "rag_documents",
        embedding_dim: int | None = None,
    ) -> None:
        if not database_url or not database_url.strip():
            raise ValueError("DATABASE_URL is required for PgVectorStore.")
        if not _IDENTIFIER_RE.match(table_name):
            raise ValueError(
                f"Invalid table_name '{table_name}'. Use letters, digits, and underscores only."
            )
        if embedding_dim is not None and embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer.")

        self.database_url = database_url.strip()
        self.table_name = table_name
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self._initialized = False

    def _import_drivers(self) -> tuple[Any, Any, Any, Any, Any]:
        try:
            import psycopg
            from psycopg import sql
            from psycopg.types.json import Jsonb
        except ImportError as exc:
            raise ImportError(
                "psycopg[binary] is required for PgVectorStore. "
                "Install it with `pip install \"psycopg[binary]>=3.2.0\"`."
            ) from exc

        try:
            from pgvector import Vector
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise ImportError(
                "pgvector is required for PgVectorStore. "
                "Install it with `pip install pgvector`."
            ) from exc

        return psycopg, sql, Jsonb, register_vector, Vector

    def _connect(self, *, register: bool = True) -> Any:
        psycopg, _, _, register_vector, _ = self._import_drivers()
        conn = psycopg.connect(self.database_url)
        if register:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()
            register_vector(conn)
        return conn

    def _table_exists(self, conn: Any) -> bool:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass(%s)", (self.table_name,))
            row = cur.fetchone()
            return bool(row and row[0] is not None)

    def _ensure_schema(self, conn: Any, dim: int) -> None:
        if self._initialized:
            return
        _, sql, _, _, _ = self._import_drivers()
        table_id = sql.Identifier(self.table_name)
        idx_collection = sql.Identifier(f"idx_{self.table_name}_collection")
        idx_source = sql.Identifier(f"idx_{self.table_name}_collection_source")
        idx_embedding = sql.Identifier(f"idx_{self.table_name}_embedding_hnsw")

        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {table} (
                        collection_name TEXT NOT NULL,
                        chunk_id TEXT NOT NULL,
                        source TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        embedding vector({dim}) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        PRIMARY KEY (collection_name, chunk_id)
                    )
                    """
                ).format(table=table_id, dim=sql.Literal(dim))
            )
            cur.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {idx} ON {table} (collection_name)"
                ).format(idx=idx_collection, table=table_id)
            )
            cur.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {idx} ON {table} (collection_name, source)"
                ).format(idx=idx_source, table=table_id)
            )
            cur.execute(
                sql.SQL(
                    """
                    CREATE INDEX IF NOT EXISTS {idx}
                    ON {table} USING hnsw (embedding vector_cosine_ops)
                    """
                ).format(idx=idx_embedding, table=table_id)
            )
        conn.commit()
        self.embedding_dim = dim
        self._initialized = True

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return

        dim = len(embeddings[0])
        if dim == 0:
            raise ValueError("Embedding vectors cannot be empty.")
        if self.embedding_dim is not None and dim != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, got {dim}. "
                "If you changed EMBEDDING_MODEL, drop/recreate the table or adjust EMBEDDING_DIM."
            )

        _, sql, Jsonb, _, Vector = self._import_drivers()
        table_id = sql.Identifier(self.table_name)
        upsert_query = sql.SQL(
            """
            INSERT INTO {table} (collection_name, chunk_id, source, content, metadata, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (collection_name, chunk_id) DO UPDATE SET
                source = EXCLUDED.source,
                content = EXCLUDED.content,
                metadata = EXCLUDED.metadata,
                embedding = EXCLUDED.embedding,
                created_at = NOW()
            """
        ).format(table=table_id)

        with self._connect(register=True) as conn:
            self._ensure_schema(conn, dim)
            with conn.cursor() as cur:
                rows = [
                    (
                        self.collection_name,
                        chunk.chunk_id,
                        str(chunk.metadata.get("source", "unknown")),
                        chunk.content,
                        Jsonb(_sanitize_metadata(chunk.metadata)),
                        Vector(vec),
                    )
                    for chunk, vec in zip(chunks, embeddings)
                ]
                cur.executemany(upsert_query, rows)
            conn.commit()

        logger.debug(
            "Upserted %d chunk(s) into pgvector table '%s' (collection='%s')",
            len(chunks),
            self.table_name,
            self.collection_name,
        )

    def query(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievalResult]:
        if not query_embedding:
            return []

        _, sql, _, _, Vector = self._import_drivers()
        table_id = sql.Identifier(self.table_name)
        limit = max(int(top_k), 1)
        query_vec = Vector(query_embedding)

        select_query = sql.SQL(
            """
            SELECT chunk_id, content, metadata, 1 - (embedding <=> %s) AS similarity
            FROM {table}
            WHERE collection_name = %s
            ORDER BY embedding <=> %s
            LIMIT %s
            """
        ).format(table=table_id)

        with self._connect(register=True) as conn:
            if not self._table_exists(conn):
                return []
            with conn.cursor() as cur:
                cur.execute(
                    select_query,
                    (query_vec, self.collection_name, query_vec, limit),
                )
                rows = cur.fetchall()

        results: list[RetrievalResult] = []
        for chunk_id, content, metadata, similarity in rows:
            score = max(0.0, min(1.0, float(similarity)))
            chunk = Chunk(
                chunk_id=chunk_id,
                content=content or "",
                metadata=dict(metadata or {}),
            )
            results.append(RetrievalResult(chunk=chunk, score=score))

        results.sort(key=lambda item: item.score, reverse=True)
        return results

    def delete_by_source(self, source: str) -> None:
        _, sql, _, _, _ = self._import_drivers()
        table_id = sql.Identifier(self.table_name)

        with self._connect(register=False) as conn:
            if not self._table_exists(conn):
                return
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("DELETE FROM {table} WHERE collection_name = %s AND source = %s").format(
                        table=table_id
                    ),
                    (self.collection_name, source),
                )
            conn.commit()

    def count(self) -> int:
        _, sql, _, _, _ = self._import_drivers()
        table_id = sql.Identifier(self.table_name)

        with self._connect(register=False) as conn:
            if not self._table_exists(conn):
                return 0
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("SELECT COUNT(*) FROM {table} WHERE collection_name = %s").format(
                        table=table_id
                    ),
                    (self.collection_name,),
                )
                row = cur.fetchone()
                return int(row[0]) if row else 0

    def reset(self) -> None:
        _, sql, _, _, _ = self._import_drivers()
        table_id = sql.Identifier(self.table_name)

        with self._connect(register=False) as conn:
            if not self._table_exists(conn):
                return
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("DELETE FROM {table} WHERE collection_name = %s").format(
                        table=table_id
                    ),
                    (self.collection_name,),
                )
            conn.commit()
        logger.info(
            "Cleared pgvector collection '%s' in table '%s'",
            self.collection_name,
            self.table_name,
        )

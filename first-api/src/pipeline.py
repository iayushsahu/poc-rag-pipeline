"""End-to-end RAG pipeline orchestrating ingestion, retrieval, and generation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

from src.chunker import RecursiveTextChunker
from src.config import Settings, get_settings
from src.embeddings import EmbeddingProvider, create_embedding_provider
from src.llm import GroqLLMClient, LLMClient
from src.loaders import DocumentLoader
from src.logger import get_logger
from src.prompts import build_rag_messages
from src.retriever import Retriever
from src.schemas import IngestionSummary, RAGResponse, RetrievalResult
from src.vector_store import PgVectorStore, VectorStore

logger = get_logger(__name__)

NO_CONTEXT_MESSAGE = (
    "I could not find relevant information in the indexed documents to answer that question."
)


class RAGPipeline:
    """High-level facade coordinating every stage of the RAG pipeline."""

    def __init__(
        self,
        settings: Settings,
        loader: DocumentLoader,
        chunker: RecursiveTextChunker,
        embeddings: EmbeddingProvider,
        vector_store: VectorStore,
        retriever: Retriever,
        llm: LLMClient | None = None,
    ) -> None:
        self.settings = settings
        self.loader = loader
        self.chunker = chunker
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.retriever = retriever
        self._llm = llm

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        require_llm: bool = False,
    ) -> "RAGPipeline":
        """Build a fully configured RAGPipeline from environment settings."""
        cfg = settings or get_settings()
        loader = DocumentLoader()
        chunker = RecursiveTextChunker(
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        embeddings = create_embedding_provider(cfg)
        vector_store = PgVectorStore(
            database_url=cfg.database_url,
            table_name=cfg.pgvector_table,
            collection_name=cfg.collection_name,
            embedding_dim=cfg.embedding_dim,
        )
        retriever = Retriever(
            embeddings=embeddings,
            vector_store=vector_store,
            default_top_k=cfg.top_k,
            score_threshold=cfg.score_threshold,
        )

        llm: LLMClient | None = None
        if require_llm:
            llm = GroqLLMClient(
                api_key=cfg.require_groq_api_key(),
                model=cfg.groq_model,
                temperature=cfg.groq_temperature,
                max_tokens=cfg.groq_max_tokens,
            )

        return cls(
            settings=cfg,
            loader=loader,
            chunker=chunker,
            embeddings=embeddings,
            vector_store=vector_store,
            retriever=retriever,
            llm=llm,
        )

    def _get_llm(self) -> LLMClient:
        if self._llm is None:
            self._llm = GroqLLMClient(
                api_key=self.settings.require_groq_api_key(),
                model=self.settings.groq_model,
                temperature=self.settings.groq_temperature,
                max_tokens=self.settings.groq_max_tokens,
            )
        return self._llm

    def ingest(
        self,
        path: str | Path | None = None,
        *,
        reset: bool = False,
    ) -> IngestionSummary:
        """Load, chunk, embed, and store documents in the vector store."""
        target_path = Path(path).resolve() if path else self.settings.documents_dir

        if reset:
            self.vector_store.reset()

        documents = self.loader.load(target_path)
        if not documents:
            return IngestionSummary(
                files_loaded=0,
                documents_loaded=0,
                chunks_indexed=0,
                collection_count=self.vector_store.count(),
            )

        sources = sorted({str(doc.metadata.get("source", "")) for doc in documents if doc.metadata.get("source")})
        # Remove previous chunks for each re-ingested source to keep index clean
        if not reset:
            for source in sources:
                self.vector_store.delete_by_source(source)

        chunks = self.chunker.chunk_documents(documents)
        if not chunks:
            return IngestionSummary(
                files_loaded=len(sources),
                documents_loaded=len(documents),
                chunks_indexed=0,
                collection_count=self.vector_store.count(),
            )

        logger.info("Embedding %d chunk(s) with %s...", len(chunks), self.embeddings.model_name)
        vectors = self.embeddings.embed_documents([chunk.content for chunk in chunks])
        self.vector_store.upsert(chunks, vectors)

        summary = IngestionSummary(
            files_loaded=len(sources),
            documents_loaded=len(documents),
            chunks_indexed=len(chunks),
            collection_count=self.vector_store.count(),
        )
        logger.info(
            "Ingestion complete: %d file(s), %d doc(s), %d chunk(s) indexed (total in store: %d).",
            summary.files_loaded,
            summary.documents_loaded,
            summary.chunks_indexed,
            summary.collection_count,
        )
        return summary

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievalResult]:
        """Retrieve relevant chunks without invoking the LLM."""
        return self.retriever.retrieve(
            query=question,
            top_k=top_k,
            score_threshold=score_threshold,
        )

    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        chat_history: Sequence[dict[str, str]] | None = None,
    ) -> RAGResponse:
        """Execute retrieve + prompt + Groq generation and return a structured response."""
        results = self.retrieve(
            question,
            top_k=top_k,
            score_threshold=score_threshold,
        )
        if not results:
            return RAGResponse(
                question=question,
                answer=NO_CONTEXT_MESSAGE,
                sources=[],
                model=self.settings.groq_model,
                usage={},
            )

        messages = build_rag_messages(question, results, chat_history=chat_history)
        llm_result = self._get_llm().generate(messages)
        return RAGResponse(
            question=question,
            answer=llm_result.content,
            sources=results,
            model=llm_result.model,
            usage=llm_result.usage,
        )

    def stream_query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        chat_history: Sequence[dict[str, str]] | None = None,
    ) -> tuple[list[RetrievalResult], Iterator[str]]:
        """Retrieve context and return (sources, token_iterator) for streaming output."""
        results = self.retrieve(
            question,
            top_k=top_k,
            score_threshold=score_threshold,
        )
        if not results:
            return [], iter([NO_CONTEXT_MESSAGE])

        messages = build_rag_messages(question, results, chat_history=chat_history)
        token_stream = self._get_llm().stream(messages)
        return results, token_stream

    def reset(self) -> None:
        """Clear all indexed vectors from the vector store."""
        self.vector_store.reset()

    def status(self) -> dict[str, object]:
        """Return a summary of pipeline configuration and current index size."""
        return {
            "groq_model": self.settings.groq_model,
            "embedding_backend": self.settings.embedding_backend,
            "embedding_model": self.settings.embedding_model,
            "vector_store": "pgvector",
            "pgvector_table": self.settings.pgvector_table,
            "documents_dir": str(self.settings.documents_dir),
            "collection_name": self.settings.collection_name,
            "indexed_chunks": self.vector_store.count(),
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
            "top_k": self.settings.top_k,
            "score_threshold": self.settings.score_threshold,
        }

"""Hugging Face embedding providers (local sentence-transformers or HF Inference API)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from src.config import Settings
from src.logger import get_logger

logger = get_logger(__name__)


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def _coerce_vector(raw: Any) -> list[float]:
    """Convert a 1D or 2D token-level embedding array into a single normalized float vector."""
    if hasattr(raw, "tolist"):
        raw = raw.tolist()

    if not raw:
        return []

    if isinstance(raw[0], (int, float)):
        return _l2_normalize([float(x) for x in raw])

    # Mean-pool 2D token embeddings (seq_len, hidden_dim)
    dim = len(raw[0])
    count = len(raw)
    pooled = [0.0] * dim
    for token_vec in raw:
        for i, val in enumerate(token_vec):
            pooled[i] += float(val)
    return _l2_normalize([val / count for val in pooled])


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding models."""

    model_name: str

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of document chunks."""

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""


class HuggingFaceLocalEmbeddings(EmbeddingProvider):
    """Generates embeddings locally using Hugging Face SentenceTransformers."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        hf_token: str = "",
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._hf_token = hf_token or None
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for local Hugging Face embeddings. "
                    "Install it with `pip install sentence-transformers`."
                ) from exc

            logger.info("Loading local Hugging Face embedding model: %s", self.model_name)
            kwargs: dict[str, Any] = {}
            if self._hf_token:
                kwargs["token"] = self._hf_token
            self._model = SentenceTransformer(self.model_name, **kwargs)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        embeddings = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) >= 32,
        )
        return [vec.tolist() for vec in embeddings]

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        prompt_text = query
        if self.model_name.lower().startswith("baai/bge-"):
            # BGE retrieval models recommend a short instruction prefix for queries
            prompt_text = f"Represent this sentence for searching relevant passages: {query}"
        embedding = model.encode(
            prompt_text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()


class HuggingFaceAPIEmbeddings(EmbeddingProvider):
    """Generates embeddings remotely via the Hugging Face Inference API."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        hf_token: str = "",
        batch_size: int = 32,
    ) -> None:
        if not hf_token.strip():
            raise ValueError(
                "HF_TOKEN is required when EMBEDDING_BACKEND=api. "
                "Create a token at https://huggingface.co/settings/tokens "
                "or switch EMBEDDING_BACKEND=local."
            )
        self.model_name = model_name
        self.batch_size = batch_size
        self._hf_token = hf_token.strip()
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from huggingface_hub import InferenceClient
            except ImportError as exc:
                raise ImportError(
                    "huggingface-hub is required for HF API embeddings. "
                    "Install it with `pip install huggingface-hub`."
                ) from exc

            self._client = InferenceClient(token=self._hf_token)
        return self._client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            for text in batch:
                raw = client.feature_extraction(text, model=self.model_name)
                vectors.append(_coerce_vector(raw))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        client = self._get_client()
        raw = client.feature_extraction(query, model=self.model_name)
        return _coerce_vector(raw)


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured Hugging Face embedding provider."""
    if settings.embedding_backend == "api":
        return HuggingFaceAPIEmbeddings(
            model_name=settings.embedding_model,
            hf_token=settings.hf_token,
            batch_size=settings.embedding_batch_size,
        )
    return HuggingFaceLocalEmbeddings(
        model_name=settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        hf_token=settings.hf_token,
    )

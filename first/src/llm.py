"""Groq LLM client wrapper supporting synchronous and streaming generation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class LLMResult:
    """Response payload returned by an LLM provider."""

    content: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)


class LLMClient(ABC):
    """Abstract chat completion client."""

    model: str

    @abstractmethod
    def generate(self, messages: Sequence[dict[str, str]]) -> LLMResult:
        """Generate a complete response for the given chat messages."""

    @abstractmethod
    def stream(self, messages: Sequence[dict[str, str]]) -> Iterator[str]:
        """Stream response text chunks as they are generated."""


class GroqLLMClient(LLMClient):
    """LLM client backed by the official Groq Python SDK."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-20b",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError(
                "A valid Groq API key is required. Set GROQ_API_KEY in first/.env."
            )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._api_key = api_key.strip()
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from groq import Groq
            except ImportError as exc:
                raise ImportError(
                    "groq SDK is required. Install it with `pip install groq`."
                ) from exc

            self._client = Groq(api_key=self._api_key)
        return self._client

    def generate(self, messages: Sequence[dict[str, str]]) -> LLMResult:
        client = self._get_client()
        completion = client.chat.completions.create(
            model=self.model,
            messages=list(messages),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        content = (completion.choices[0].message.content or "").strip()
        usage_obj = getattr(completion, "usage", None)
        usage: dict[str, int] = {}
        if usage_obj is not None:
            usage = {
                "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
            }

        return LLMResult(content=content, model=self.model, usage=usage)

    def stream(self, messages: Sequence[dict[str, str]]) -> Iterator[str]:
        client = self._get_client()
        stream_response = client.chat.completions.create(
            model=self.model,
            messages=list(messages),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )

        for chunk in stream_response:
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            token = getattr(delta, "content", None)
            if token:
                yield token

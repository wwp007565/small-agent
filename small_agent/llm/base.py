"""Abstract interface for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator

from small_agent.schema import LLMResponse, Message, StreamEvent


class BaseLLMClient(ABC):
    """Minimal contract every LLM provider adapter must implement.

    To add Anthropic, Gemini native API, or a local mock for testing,
    subclass BaseLLMClient and implement `chat()` (and optionally override `chat_stream()`).
    """

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Send messages + optional tool schemas to the model and return a normalized response."""

    def chat_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream normalized events ending with a `done` event carrying the full LLMResponse.

        Subclasses that support true SSE streaming should override this method.
        The default implementation falls back to blocking `chat()`, keeping all
        mock/custom clients compatible without extra boilerplate.
        """
        response = self.chat(messages=messages, tools=tools)
        if response.content:
            yield StreamEvent(type="text_delta", text=response.content)
        yield StreamEvent(type="done", response=response)

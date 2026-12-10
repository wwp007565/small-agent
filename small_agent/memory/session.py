"""Memory abstractions and JSON-serializable session memory.

Isolating context behind BaseMemory makes it straightforward to swap in
token-budget compaction, summary memory, or vector RAG later.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

from small_agent.schema import Message


class BaseMemory(ABC):
    """Minimal contract for storing and retrieving conversation context."""

    @abstractmethod
    def add(self, message: Message) -> None:
        """Append a message to memory."""

    @abstractmethod
    def get_messages(self) -> list[Message]:
        """Return the ordered messages to send to the LLM."""

    @abstractmethod
    def clear(self) -> None:
        """Reset conversation history (keeping system prompt if configured)."""


class SessionMemory(BaseMemory):
    """In-memory message history with optional sliding window and JSON persistence."""

    def __init__(
        self,
        system_prompt: str | None = None,
        max_messages: int | None = None,
        dynamic_context_provider: Callable[[], str] | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_messages = max_messages
        self.dynamic_context_provider = dynamic_context_provider
        self._messages: list[Message] = []

    def _build_system_content(self) -> str:
        parts: list[str] = []
        if self.system_prompt:
            parts.append(self.system_prompt)
        if self.dynamic_context_provider is not None:
            extra = (self.dynamic_context_provider() or "").strip()
            if extra:
                parts.append(extra)
        return "\n\n".join(parts)

    def add(self, message: Message) -> None:
        self._messages.append(message)

    def get_messages(self) -> list[Message]:
        history = list(self._messages)
        if self.max_messages is not None and len(history) > self.max_messages:
            history = history[-self.max_messages :]
            # Never start a trimmed window with an orphan tool message;
            # OpenAI-compatible APIs require every tool message to follow its assistant tool_call.
            while history and history[0].role == "tool":
                history.pop(0)

        sys_content = self._build_system_content()
        if sys_content:
            return [Message(role="system", content=sys_content), *history]
        return history

    def clear(self) -> None:
        self._messages.clear()

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "system_prompt": self.system_prompt,
            "messages": [msg.to_dict() for msg in self._messages],
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path, max_messages: int | None = None) -> SessionMemory:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        memory = cls(
            system_prompt=data.get("system_prompt"),
            max_messages=max_messages,
        )
        for item in data.get("messages", []):
            memory.add(Message.from_dict(item))
        return memory

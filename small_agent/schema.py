"""Unified data models shared across LLM, Memory, Tools, and Agent Core.

Keeping these dataclasses provider-agnostic isolates the rest of the codebase
from any specific vendor SDK (OpenAI, Anthropic, Gemini, Ollama, etc.).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    """Represents a single tool invocation requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    parse_error: str | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        args_str = (
            self.raw_arguments
            if self.raw_arguments
            else json.dumps(self.arguments, ensure_ascii=False)
        )
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": args_str,
            },
        }

    @classmethod
    def from_openai_dict(cls, data: dict[str, Any]) -> ToolCall:
        func = data.get("function", {})
        raw_args = func.get("arguments", "{}")
        parsed: dict[str, Any] = {}
        parse_error: str | None = None

        if isinstance(raw_args, dict):
            parsed = raw_args
            raw_str = json.dumps(raw_args, ensure_ascii=False)
        elif isinstance(raw_args, str):
            raw_str = raw_args
            stripped = raw_args.strip()
            if stripped:
                try:
                    loaded = json.loads(stripped)
                    if isinstance(loaded, dict):
                        parsed = loaded
                    else:
                        parse_error = (
                            f"Tool arguments must be a JSON object, got {type(loaded).__name__}"
                        )
                except json.JSONDecodeError as exc:
                    parse_error = f"Invalid JSON in tool arguments: {exc}"
        else:
            raw_str = str(raw_args)
            parse_error = f"Unsupported tool arguments type: {type(raw_args).__name__}"

        return cls(
            id=str(data.get("id", "")),
            name=str(func.get("name", "")),
            arguments=parsed,
            raw_arguments=raw_str,
            parse_error=parse_error,
        )


@dataclass
class ToolResult:
    """Represents the output of executing a tool."""

    tool_call_id: str
    name: str
    output: str
    is_error: bool = False


@dataclass
class Message:
    """A single message in the conversation history."""

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
        }
        if self.role == "assistant" and self.tool_calls:
            payload["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        if self.role == "tool" and self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        return payload

    def to_dict(self) -> dict[str, Any]:
        """Serialize message for persistence (JSON)."""
        data: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
        }
        if self.tool_calls:
            data["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            data["name"] = self.name
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        tool_calls = [
            ToolCall.from_openai_dict(tc) for tc in data.get("tool_calls", [])
        ]
        return cls(
            role=data["role"],
            content=data.get("content", "") or "",
            tool_calls=tool_calls,
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


@dataclass
class Usage:
    """Token usage statistics for a single LLM call or accumulated run."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


@dataclass
class LLMResponse:
    """Normalized response returned by any LLM client."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage = field(default_factory=Usage)

    @property
    def has_tool_calls(self) -> bool:
        return len(self.tool_calls) > 0


StreamEventType = Literal["text_delta", "reasoning_delta", "tool_call_delta", "done"]


@dataclass
class StreamEvent:
    """Normalized incremental event emitted by `BaseLLMClient.chat_stream()`."""

    type: StreamEventType
    text: str = ""
    tool_index: int | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    arguments_delta: str = ""
    response: LLMResponse | None = None


class ToolCallStreamAssembler:
    """Incrementally assembles streamed OpenAI `delta.tool_calls` fragments by index.

    OpenAI-compatible SSE streams split each tool call across multiple chunks:
      chunk 1: {"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": ""}}
      chunk 2: {"index": 0, "function": {"arguments": "{\"path\": "}}
      chunk 3: {"index": 0, "function": {"arguments": "\"README.md\"}"}}
    Parallel tool calls may interleave with different `index` values (0, 1, ...).
    """

    def __init__(self) -> None:
        self._buffers: dict[int, dict[str, str]] = {}

    def feed(self, delta_tc: dict[str, Any]) -> StreamEvent:
        """Merge a single raw `delta.tool_calls[i]` dict and return a StreamEvent."""
        raw_index = delta_tc.get("index")
        if raw_index is None:
            # Fallback for non-standard servers omitting `index`
            if delta_tc.get("id") and self._buffers:
                index = max(self._buffers) + 1
            else:
                index = max(self._buffers) if self._buffers else 0
        else:
            index = int(raw_index)

        buf = self._buffers.setdefault(index, {"id": "", "name": "", "arguments": ""})

        tc_id = delta_tc.get("id")
        if tc_id:
            buf["id"] = str(tc_id)

        func = delta_tc.get("function") or {}
        name_part = func.get("name") or ""
        if name_part:
            buf["name"] += str(name_part)

        args_part = func.get("arguments") or ""
        if isinstance(args_part, dict):
            args_part = json.dumps(args_part, ensure_ascii=False)
        else:
            args_part = str(args_part)
        if args_part:
            buf["arguments"] += args_part

        return StreamEvent(
            type="tool_call_delta",
            tool_index=index,
            tool_call_id=buf["id"] or None,
            tool_name=str(name_part) if name_part else None,
            arguments_delta=args_part,
        )

    def build(self) -> list[ToolCall]:
        """Finalize and parse all buffered tool calls in index order."""
        assembled: list[ToolCall] = []
        for index in sorted(self._buffers):
            buf = self._buffers[index]
            assembled.append(
                ToolCall.from_openai_dict(
                    {
                        "id": buf["id"] or f"call_{index}",
                        "type": "function",
                        "function": {
                            "name": buf["name"],
                            "arguments": buf["arguments"],
                        },
                    }
                )
            )
        return assembled

"""Plugin-style Tool abstraction and ToolRegistry dispatcher with observation offloading."""

from __future__ import annotations

import re
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from small_agent.schema import ToolCall, ToolResult


def _safe_filename_part(value: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", value or "")[:40]
    return cleaned or fallback


class BaseTool(ABC):
    """Base class for all Agent tools.

    Subclasses only need to declare `name`, `description`, `parameters`
    (JSON Schema), and implement `execute(**kwargs) -> str`.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    is_read_only: bool = False

    def is_concurrency_safe(self, arguments: dict[str, Any] | None = None) -> bool:
        """Whether this tool invocation can safely run concurrently with other safe tools."""
        return self.is_read_only

    @abstractmethod
    def execute(self, **kwargs: Any) -> str:
        """Run the tool and return a textual observation for the LLM."""

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class FunctionTool(BaseTool):
    """Wrap any plain Python callable as a BaseTool without writing a subclass."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        fn: Callable[..., Any],
        is_read_only: bool = False,
    ) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters
        self._fn = fn
        self.is_read_only = is_read_only

    def execute(self, **kwargs: Any) -> str:
        result = self._fn(**kwargs)
        return str(result)


class ToolRegistry:
    """Central registry for managing, safely invoking, and offloading oversized tool outputs."""

    def __init__(
        self,
        max_output_chars: int = 8000,
        offload_dir: str | Path | None = None,
        workspace_dir: str | Path | None = None,
        preview_head_chars: int = 2500,
        preview_tail_chars: int = 2500,
        max_offload_files: int = 50,
    ) -> None:
        self._tools: dict[str, BaseTool] = {}
        self.max_output_chars = max(200, max_output_chars)
        self.offload_dir = Path(offload_dir).resolve() if offload_dir is not None else None
        self.workspace_dir = Path(workspace_dir).resolve() if workspace_dir is not None else None
        self.preview_head_chars = max(100, preview_head_chars)
        self.preview_tail_chars = max(100, preview_tail_chars)
        self.max_offload_files = max(1, max_offload_files)
        self._offload_lock = threading.Lock()
        self._offload_seq = 0

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def execute(self, tool_call: ToolCall) -> ToolResult:
        """Execute a tool call safely; never crash the Agent loop on tool errors.

        Returning errors as ToolResult allows the LLM to inspect the failure
        and self-correct on the next step.
        """
        if tool_call.parse_error:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=f"Error parsing arguments for '{tool_call.name}': {tool_call.parse_error}",
                is_error=True,
            )

        tool = self._tools.get(tool_call.name)
        if tool is None:
            available = ", ".join(sorted(self._tools)) or "(none)"
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=f"Error: Unknown tool '{tool_call.name}'. Available tools: {available}",
                is_error=True,
            )

        try:
            raw_output = tool.execute(**tool_call.arguments)
            output = self._format_output(tool_call, str(raw_output))
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=output,
                is_error=False,
            )
        except TypeError as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=f"Error: Invalid arguments for '{tool_call.name}': {exc}",
                is_error=True,
            )
        except Exception as exc:
            return ToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=f"Error executing '{tool_call.name}': {exc}",
                is_error=True,
            )

    def _format_output(self, tool_call: ToolCall, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        if self.offload_dir is not None:
            return self._offload_output(tool_call, text)
        return self._truncate_head_tail(text)

    def _truncate_head_tail(self, text: str) -> str:
        head_n = min(self.preview_head_chars, self.max_output_chars // 2)
        tail_n = min(self.preview_tail_chars, self.max_output_chars - head_n)
        omitted = len(text) - head_n - tail_n
        if omitted <= 0:
            return text[: self.max_output_chars]
        return (
            f"{text[:head_n]}\n\n"
            f"... [truncated {omitted} chars; refine your query or line range] ...\n\n"
            f"{text[-tail_n:]}"
        )

    def _offload_output(self, tool_call: ToolCall, text: str) -> str:
        assert self.offload_dir is not None
        with self._offload_lock:
            self.offload_dir.mkdir(parents=True, exist_ok=True)
            self._offload_seq += 1
            seq = self._offload_seq
            call_part = _safe_filename_part(tool_call.id, f"call{seq}")
            name_part = _safe_filename_part(tool_call.name, "tool")
            target = self.offload_dir / f"{seq:04d}_{call_part}_{name_part}.txt"
            target.write_text(text, encoding="utf-8")
            self._prune_offload_dir_unlocked()

        display_path = str(target)
        if self.workspace_dir is not None:
            try:
                display_path = target.relative_to(self.workspace_dir).as_posix()
            except ValueError:
                pass

        head_n = min(self.preview_head_chars, self.max_output_chars // 2)
        tail_n = min(self.preview_tail_chars, self.max_output_chars - head_n)
        omitted = max(0, len(text) - head_n - tail_n)
        total_lines = text.count("\n") + 1

        head = text[:head_n].rstrip()
        tail = text[-tail_n:].lstrip()
        return (
            f"{head}\n\n"
            f"... [offloaded {omitted} omitted chars ({total_lines} total lines, "
            f"{len(text)} total chars) to {display_path}] ...\n"
            f'Tip: Use `read_file(path="{display_path}", start_line=..., end_line=...)` '
            f'or `grep_search(path="{display_path}", query="...")` to inspect full details.\n\n'
            f"{tail}"
        )

    def _prune_offload_dir_unlocked(self) -> None:
        if self.offload_dir is None or not self.offload_dir.is_dir():
            return
        files = sorted(
            (p for p in self.offload_dir.iterdir() if p.is_file() and p.suffix == ".txt"),
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        excess = len(files) - self.max_offload_files
        for old_file in files[: max(0, excess)]:
            try:
                old_file.unlink()
            except OSError:
                pass

"""Plugin-style Tool abstraction and ToolRegistry dispatcher."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from small_agent.schema import ToolCall, ToolResult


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
    """Central registry for managing and safely invoking tools."""

    def __init__(self, max_output_chars: int = 8000) -> None:
        self._tools: dict[str, BaseTool] = {}
        self.max_output_chars = max_output_chars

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
            output = self._truncate(str(raw_output))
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

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        omitted = len(text) - self.max_output_chars
        return (
            f"{text[: self.max_output_chars]}\n"
            f"... [truncated {omitted} chars; refine your query or line range]"
        )

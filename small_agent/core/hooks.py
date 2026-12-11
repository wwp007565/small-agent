"""Lifecycle hooks for observability, tracing, and human-in-the-loop control."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from small_agent.schema import LLMResponse, Message, StreamEvent, ToolCall, ToolResult


class AgentHooks:
    """Base lifecycle hook. Override only the callbacks you need."""

    def on_step_start(self, step: int) -> None:
        pass

    def before_llm_call(self, messages: list[Message]) -> None:
        pass

    def on_llm_stream_event(self, event: StreamEvent) -> None:
        """Called for each incremental event when Agent runs with `stream=True`."""
        pass

    def after_llm_call(self, response: LLMResponse) -> None:
        pass

    def before_tool_call(self, tool_call: ToolCall) -> bool:
        """Return False to reject executing this tool call."""
        return True

    def after_tool_call(self, tool_call: ToolCall, result: ToolResult) -> None:
        pass


class ConsoleLoggerHook(AgentHooks):
    """Pretty-prints each reasoning step, streamed output, tool calls, and token usage."""

    def __init__(self, preview_chars: int = 240, stream: bool = False) -> None:
        self.preview_chars = preview_chars
        self.stream = stream
        self._in_reasoning = False
        self._in_text = False
        self._streamed_text_this_step = False
        self._announced_tool_indices: set[int] = set()

    def on_step_start(self, step: int) -> None:
        self._in_reasoning = False
        self._in_text = False
        self._streamed_text_this_step = False
        self._announced_tool_indices.clear()
        print(f"\n\033[90m--- [Step {step}] ---\033[0m")

    def _finish_live_line(self) -> None:
        if self._in_reasoning:
            print("\033[0m", flush=True)
            self._in_reasoning = False
        if self._in_text:
            print("", flush=True)
            self._in_text = False

    def on_llm_stream_event(self, event: StreamEvent) -> None:
        if not self.stream:
            return

        if event.type == "reasoning_delta" and event.text:
            if not self._in_reasoning:
                self._finish_live_line()
                print("\033[90m[Reasoning] ", end="", flush=True)
                self._in_reasoning = True
            print(event.text, end="", flush=True)

        elif event.type == "text_delta" and event.text:
            if self._in_reasoning:
                self._finish_live_line()
            if not self._in_text:
                print("\033[1;34m[Assistant]\033[0m ", end="", flush=True)
                self._in_text = True
                self._streamed_text_this_step = True
            print(event.text, end="", flush=True)

        elif event.type == "tool_call_delta":
            if (
                event.tool_index is not None
                and event.tool_name
                and event.tool_index not in self._announced_tool_indices
            ):
                self._finish_live_line()
                self._announced_tool_indices.add(event.tool_index)
                print(
                    f"\033[90m[Streaming Tool] {event.tool_name}...\033[0m",
                    flush=True,
                )

        elif event.type == "done":
            self._finish_live_line()

    def after_llm_call(self, response: LLMResponse) -> None:
        self._finish_live_line()
        if (
            not self._streamed_text_this_step
            and response.content.strip()
            and response.has_tool_calls
        ):
            print(f"\033[36m[Thought]\033[0m {response.content.strip()}")
        if response.usage.total_tokens > 0:
            u = response.usage
            print(
                f"\033[90m[Tokens] prompt={u.prompt_tokens} "
                f"completion={u.completion_tokens} total={u.total_tokens}\033[0m"
            )

    def before_tool_call(self, tool_call: ToolCall) -> bool:
        args_str = json.dumps(tool_call.arguments, ensure_ascii=False)
        print(f"\033[33m[Tool Call]\033[0m {tool_call.name}({args_str})")
        return True

    def after_tool_call(self, tool_call: ToolCall, result: ToolResult) -> None:
        color = "\033[31m" if result.is_error else "\033[32m"
        label = "Tool Error" if result.is_error else "Tool Result"
        preview = result.output.replace("\n", " \\n ")
        if len(preview) > self.preview_chars:
            preview = preview[: self.preview_chars] + "..."
        print(f"{color}[{label}]\033[0m {tool_call.name} -> {preview}")


class ApprovalHook(AgentHooks):
    """Human-in-the-loop gate: asks for terminal confirmation on sensitive tools."""

    def __init__(
        self, sensitive_tools: Iterable[str] = ("run_shell", "write_file", "edit_file")
    ) -> None:
        self.sensitive_tools = set(sensitive_tools)

    def before_tool_call(self, tool_call: ToolCall) -> bool:
        if tool_call.name not in self.sensitive_tools:
            return True
        args_str = json.dumps(tool_call.arguments, ensure_ascii=False)
        try:
            answer = input(
                f"\033[35m[Approval Required]\033[0m Allow {tool_call.name}({args_str})? [y/N]: "
            ).strip()
        except EOFError:
            return False
        return answer.lower() in ("y", "yes")


class TraceHook(AgentHooks):
    """Records structured execution traces in memory and optionally to a JSONL file.

    Useful for both debugging real LLM runs and writing trajectory assertions in evals.
    """

    def __init__(
        self,
        trace_path: str | Path | None = None,
        record_messages: bool = False,
    ) -> None:
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.record_messages = record_messages
        self.events: list[dict[str, Any]] = []
        self.tool_calls: list[ToolCall] = []
        self.tool_results: list[ToolResult] = []
        self._llm_started_at: float | None = None
        self._first_token_at: float | None = None
        self._tool_started_at: dict[str, float] = {}

        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def tool_names(self) -> list[str]:
        return [tc.name for tc in self.tool_calls]

    def _emit(self, event_type: str, **payload: Any) -> None:
        record: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            **payload,
        }
        self.events.append(record)
        if self.trace_path is not None:
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def on_step_start(self, step: int) -> None:
        self._emit("step_start", step=step)

    def before_llm_call(self, messages: list[Message]) -> None:
        self._llm_started_at = time.perf_counter()
        self._first_token_at = None
        payload: dict[str, Any] = {"message_count": len(messages)}
        if self.record_messages:
            payload["messages"] = [m.to_dict() for m in messages]
        self._emit("llm_request", **payload)

    def on_llm_stream_event(self, event: StreamEvent) -> None:
        if self._first_token_at is None and event.type in (
            "text_delta",
            "reasoning_delta",
            "tool_call_delta",
        ):
            self._first_token_at = time.perf_counter()

    def after_llm_call(self, response: LLMResponse) -> None:
        latency_ms = (
            round((time.perf_counter() - self._llm_started_at) * 1000, 1)
            if self._llm_started_at is not None
            else None
        )
        ttft_ms = (
            round((self._first_token_at - self._llm_started_at) * 1000, 1)
            if self._llm_started_at is not None and self._first_token_at is not None
            else None
        )
        self._llm_started_at = None
        self._first_token_at = None
        payload: dict[str, Any] = {
            "latency_ms": latency_ms,
            "finish_reason": response.finish_reason,
            "content": response.content,
            "tool_calls": [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                for tc in response.tool_calls
            ],
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            },
        }
        if ttft_ms is not None:
            payload["ttft_ms"] = ttft_ms
        self._emit("llm_response", **payload)

    def before_tool_call(self, tool_call: ToolCall) -> bool:
        self.tool_calls.append(tool_call)
        self._tool_started_at[tool_call.id] = time.perf_counter()
        self._emit(
            "tool_call",
            tool_call_id=tool_call.id,
            name=tool_call.name,
            arguments=tool_call.arguments,
        )
        return True

    def after_tool_call(self, tool_call: ToolCall, result: ToolResult) -> None:
        self.tool_results.append(result)
        started = self._tool_started_at.pop(tool_call.id, None)
        latency_ms = (
            round((time.perf_counter() - started) * 1000, 1)
            if started is not None
            else None
        )
        self._emit(
            "tool_result",
            tool_call_id=result.tool_call_id,
            name=result.name,
            is_error=result.is_error,
            latency_ms=latency_ms,
            output=result.output,
        )

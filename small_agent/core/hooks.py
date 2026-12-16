"""Lifecycle hooks for observability, tracing, and human-in-the-loop control."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from small_agent.core.permissions import PermissionPolicy
from small_agent.schema import LLMResponse, Message, StreamEvent, ToolCall, ToolResult


class LoopAbortError(RuntimeError):
    """Raised by LoopGuardHook to gracefully abort a stuck Agent turn."""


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

    def before_tool_call(self, tool_call: ToolCall) -> bool | str:
        """Return True to allow, False to reject, or a non-empty str as a custom rejection reason."""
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
    """Policy-aware human-in-the-loop gate for terminal sessions.

    When `policy` is provided:
      - `deny`  -> always blocks immediately (even when `require_approval=False`)
      - `allow` -> auto-approves without prompting (e.g. `git status`, `unittest`)
      - `ask`   -> prompts `[y/N]` when `require_approval=True`, else auto-allows
    """

    def __init__(
        self,
        sensitive_tools: Iterable[str] = ("run_shell", "write_file", "edit_file"),
        policy: PermissionPolicy | None = None,
        require_approval: bool = True,
    ) -> None:
        self.sensitive_tools = set(sensitive_tools)
        self.policy = policy
        self.require_approval = require_approval

    def before_tool_call(self, tool_call: ToolCall) -> bool | str:
        if self.policy is not None:
            verdict = self.policy.evaluate(tool_call)
            if verdict.decision == "deny":
                return f"Denied by security policy: {verdict.reason}"
            if verdict.decision == "allow":
                return True
            if not self.require_approval:
                return True
        else:
            if not self.require_approval or tool_call.name not in self.sensitive_tools:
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


class LoopGuardHook(AgentHooks):
    """Detects repetitive tool loops and ping-pong oscillations.

    Graduated intervention:
      1. Strike 1..max_strikes-1 (Soft Reject): blocks the redundant tool call and
         returns an explicit corrective hint to steer the model onto a new approach.
      2. Strike >= max_strikes (Hard Abort): raises `LoopAbortError` so `Agent.run()`
         exits cleanly and saves tokens instead of burning through `max_steps`.
    """

    def __init__(
        self,
        repeat_threshold: int = 3,
        ping_pong_cycles: int = 2,
        max_strikes: int = 2,
        window_size: int = 12,
    ) -> None:
        self.repeat_threshold = max(2, repeat_threshold)
        self.ping_pong_cycles = max(2, ping_pong_cycles)
        self.max_strikes = max(1, max_strikes)
        self.window_size = max(6, window_size)
        self._history: list[tuple[str, str]] = []
        self._strikes = 0
        self.warnings: list[str] = []

    def reset(self) -> None:
        self._history.clear()
        self._strikes = 0

    def on_step_start(self, step: int) -> None:
        # Reset per-turn loop state at the start of every `Agent.run()` turn
        if step == 1:
            self.reset()

    @staticmethod
    def _signature(tool_call: ToolCall) -> tuple[str, str]:
        canonical_args = json.dumps(tool_call.arguments, sort_keys=True, ensure_ascii=False)
        return (tool_call.name, canonical_args)

    def _detect_loop(self, sig: tuple[str, str]) -> str | None:
        # 1. Consecutive identical tool calls: [A, A] + incoming A -> repeat_threshold=3
        needed = self.repeat_threshold - 1
        if len(self._history) >= needed and all(prev == sig for prev in self._history[-needed:]):
            return (
                f"consecutive identical call '{sig[0]}' "
                f"({self.repeat_threshold} times in a row)"
            )

        # 2. Ping-pong oscillation: [A, B, A] + incoming B (2 full cycles of A <-> B)
        cycle_len = self.ping_pong_cycles * 2
        candidate = [*self._history[-(cycle_len - 1) :], sig]
        if len(candidate) == cycle_len:
            a, b = candidate[0], candidate[1]
            if a != b and all(
                candidate[idx] == (a if idx % 2 == 0 else b) for idx in range(cycle_len)
            ):
                return (
                    f"ping-pong oscillation between '{a[0]}' and '{b[0]}' "
                    f"({self.ping_pong_cycles} cycles)"
                )
        return None

    def before_tool_call(self, tool_call: ToolCall) -> bool | str:
        sig = self._signature(tool_call)
        reason = self._detect_loop(sig)

        self._history.append(sig)
        if len(self._history) > self.window_size:
            self._history = self._history[-self.window_size :]

        if reason is None:
            return True

        self._strikes += 1
        self.warnings.append(reason)

        if self._strikes >= self.max_strikes:
            raise LoopAbortError(
                f"Aborted after {self._strikes} loop detections: {reason}."
            )

        return (
            f"Loop detected ({reason}). Stop repeating the exact same tool call; "
            "inspect previous error messages or files, try a fundamentally different "
            "approach, or explain the blocker directly to the user."
        )

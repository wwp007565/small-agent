"""Core ReAct / Tool-Use Agent loop."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
from typing import Any

from small_agent.core.hooks import AgentHooks, LoopAbortError
from small_agent.llm.base import BaseLLMClient
from small_agent.memory.session import BaseMemory, SessionMemory
from small_agent.schema import LLMResponse, Message, ToolCall, ToolResult, Usage
from small_agent.tools.base import ToolRegistry

DEFAULT_SYSTEM_PROMPT = (
    "You are small-agent, a helpful AI assistant with access to workspace tools. "
    "Use tools when you need to inspect files, modify files, or run commands. "
    "If a tool returns an error, inspect the error message and try a corrected approach. "
    "Respond concisely in the user's language once you have enough information."
)


@dataclass
class AgentResult:
    """Summary returned after one `Agent.run()` turn finishes."""

    content: str
    steps: int
    usage: Usage = field(default_factory=Usage)
    stopped_by_max_steps: bool = False
    stopped_reason: str | None = None


class Agent:
    """Minimal, extensible Tool-Use Agent engine.

    Dependencies (LLM, Tools, Memory, Hooks) are all injected via constructor,
    making every layer independently replaceable and testable.
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        tools: ToolRegistry | None = None,
        memory: BaseMemory | None = None,
        hooks: list[AgentHooks] | None = None,
        max_steps: int = 10,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        stream: bool = False,
        parallel_tool_calls: bool = True,
        max_tool_workers: int = 4,
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.memory = memory or SessionMemory(system_prompt=system_prompt)
        self.hooks = hooks or []
        self.max_steps = max(1, max_steps)
        self.stream = stream
        self.parallel_tool_calls = parallel_tool_calls
        self.max_tool_workers = max(1, max_tool_workers)

    def _is_call_concurrency_safe(self, tool_call: ToolCall) -> bool:
        if tool_call.parse_error:
            return True
        tool = self.tools.get(tool_call.name)
        if tool is None:
            return True
        return tool.is_concurrency_safe(tool_call.arguments)

    def _execute_tool_calls(
        self,
        tool_calls: list[ToolCall],
        cancel_event: threading.Event | None = None,
    ) -> list[ToolResult]:
        """Execute a turn's tool calls with concurrent batching for read-only tools.

        - `before_tool_call` hooks always run sequentially on the main thread (safe for
          interactive ApprovalHook prompts and console logging).
        - Consecutive allowed, concurrency-safe tool calls run in parallel via a
          ThreadPoolExecutor; mutating tools (`edit_file`, `write_file`, `run_shell`)
          act as serial causal barriers.
        - Results, `after_tool_call` hooks, and memory appends preserve exact original order.
        """
        # 1. Pre-flight hooks on main thread
        # Each entry: (tool_call, rejection_message_or_None, can_parallel)
        prepared: list[tuple[ToolCall, str | None, bool]] = []
        for tc in tool_calls:
            if cancel_event is not None and cancel_event.is_set():
                prepared.append((tc, "[Cancelled by user]", False))
                continue
            rejection: str | None = None
            for hook in self.hooks:
                verdict = hook.before_tool_call(tc)
                if verdict is False:
                    rejection = f"Tool call '{tc.name}' was rejected by user/policy hook."
                    break
                if isinstance(verdict, str) and verdict:
                    rejection = verdict
                    break
            allowed = rejection is None
            can_parallel = (
                self.parallel_tool_calls
                and allowed
                and self._is_call_concurrency_safe(tc)
            )
            prepared.append((tc, rejection, can_parallel))

        # 2. Group consecutive concurrency-safe calls into parallel batches;
        #    mutating or rejected calls run individually in sequence.
        results: list[ToolResult | None] = [None] * len(tool_calls)
        i = 0
        while i < len(prepared):
            tc, rejection, can_parallel = prepared[i]
            if cancel_event is not None and cancel_event.is_set():
                results[i] = ToolResult(
                    tool_call_id=tc.id,
                    name=tc.name,
                    output="[Cancelled by user]",
                    is_error=True,
                )
                i += 1
                continue

            if rejection is not None:
                results[i] = ToolResult(
                    tool_call_id=tc.id,
                    name=tc.name,
                    output=rejection,
                    is_error=True,
                )
                i += 1
                continue

            if not can_parallel:
                results[i] = self.tools.execute(tc)
                i += 1
                continue

            # Collect maximal contiguous run of concurrency-safe calls
            batch_indices = [i]
            j = i + 1
            while j < len(prepared) and prepared[j][2]:
                batch_indices.append(j)
                j += 1

            if len(batch_indices) == 1:
                results[i] = self.tools.execute(tc)
            else:
                workers = min(self.max_tool_workers, len(batch_indices))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    future_map = {
                        idx: pool.submit(self.tools.execute, prepared[idx][0])
                        for idx in batch_indices
                    }
                    for idx, fut in future_map.items():
                        results[idx] = fut.result()
            i = j

        final_results: list[ToolResult] = []
        for tc, res in zip(tool_calls, results):
            assert res is not None
            for hook in self.hooks:
                hook.after_tool_call(tc, res)
            final_results.append(res)
        return final_results

    def _call_llm(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[LLMResponse, bool]:
        """Call LLM (blocking or streaming) and return `(response, was_cancelled)`."""
        if cancel_event is not None and cancel_event.is_set():
            return LLMResponse(), True

        if not self.stream:
            resp = self.llm.chat(messages=messages, tools=tools)
            return resp, bool(cancel_event is not None and cancel_event.is_set())

        final_response: LLMResponse | None = None
        partial_text: list[str] = []
        for event in self.llm.chat_stream(messages=messages, tools=tools):
            if cancel_event is not None and cancel_event.is_set():
                return LLMResponse(content="".join(partial_text)), True
            if event.type == "text_delta" and event.text:
                partial_text.append(event.text)
            for hook in self.hooks:
                hook.on_llm_stream_event(event)
            if event.type == "done" and event.response is not None:
                final_response = event.response

        if final_response is None:
            return LLMResponse(content="".join(partial_text)), False
        return final_response, False

    def _cancel_result(
        self,
        step: int,
        total_usage: Usage,
        partial_content: str = "",
        pending_tool_calls: list[ToolCall] | None = None,
    ) -> AgentResult:
        cancel_note = "[Cancelled by user]"
        if pending_tool_calls:
            for tc in pending_tool_calls:
                self.memory.add(
                    Message(
                        role="tool",
                        content=cancel_note,
                        tool_call_id=tc.id,
                        name=tc.name,
                    )
                )
        final_text = (
            f"{partial_content.rstrip()}\n\n{cancel_note}"
            if partial_content.strip()
            else cancel_note
        )
        self.memory.add(Message(role="assistant", content=final_text))
        return AgentResult(
            content=final_text,
            steps=step,
            usage=total_usage,
            stopped_by_max_steps=False,
            stopped_reason="cancelled",
        )

    def run(
        self,
        user_input: str,
        cancel_event: threading.Event | None = None,
    ) -> AgentResult:
        """Execute a single user turn through the Reason -> Act -> Observe loop."""
        self.memory.add(Message(role="user", content=user_input))
        total_usage = Usage()
        tool_schemas = self.tools.to_openai_tools()

        for step in range(1, self.max_steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                return self._cancel_result(step=step - 1, total_usage=total_usage)

            for hook in self.hooks:
                hook.on_step_start(step)

            messages = self.memory.get_messages()
            for hook in self.hooks:
                hook.before_llm_call(messages)

            try:
                response, cancelled = self._call_llm(
                    messages=messages,
                    tools=tool_schemas if tool_schemas else None,
                    cancel_event=cancel_event,
                )
            except KeyboardInterrupt:
                return self._cancel_result(step=step, total_usage=total_usage)

            total_usage.add(response.usage)

            if cancelled:
                return self._cancel_result(
                    step=step,
                    total_usage=total_usage,
                    partial_content=response.content,
                )

            for hook in self.hooks:
                hook.after_llm_call(response)

            # Record assistant message (may contain text, tool_calls, or both)
            self.memory.add(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            # Stop condition: no tool calls means the model produced a final reply
            if not response.has_tool_calls:
                return AgentResult(
                    content=response.content,
                    steps=step,
                    usage=total_usage,
                    stopped_by_max_steps=False,
                )

            # Execute requested tool calls (parallel for read-only batches, serial for mutating)
            try:
                tool_results = self._execute_tool_calls(
                    response.tool_calls,
                    cancel_event=cancel_event,
                )
            except KeyboardInterrupt:
                return self._cancel_result(
                    step=step,
                    total_usage=total_usage,
                    pending_tool_calls=response.tool_calls,
                )
            except LoopAbortError as exc:
                # Keep conversation history protocol-valid by pairing every pending tool_call
                abort_msg = f"[Stopped by LoopGuard] {exc}"
                for tc in response.tool_calls:
                    self.memory.add(
                        Message(
                            role="tool",
                            content=abort_msg,
                            tool_call_id=tc.id,
                            name=tc.name,
                        )
                    )
                self.memory.add(Message(role="assistant", content=abort_msg))
                return AgentResult(
                    content=abort_msg,
                    steps=step,
                    usage=total_usage,
                    stopped_by_max_steps=False,
                    stopped_reason="loop_detected",
                )

            for result in tool_results:
                self.memory.add(
                    Message(
                        role="tool",
                        content=result.output,
                        tool_call_id=result.tool_call_id,
                        name=result.name,
                    )
                )

            if cancel_event is not None and cancel_event.is_set():
                return self._cancel_result(step=step, total_usage=total_usage)

        return AgentResult(
            content=(
                f"[Reached max_steps={self.max_steps} before obtaining a final answer.]"
            ),
            steps=self.max_steps,
            usage=total_usage,
            stopped_by_max_steps=True,
            stopped_reason="max_steps",
        )

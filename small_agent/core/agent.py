"""Core ReAct / Tool-Use Agent loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from small_agent.core.hooks import AgentHooks
from small_agent.llm.base import BaseLLMClient
from small_agent.memory.session import BaseMemory, SessionMemory
from small_agent.schema import LLMResponse, Message, ToolResult, Usage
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
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.memory = memory or SessionMemory(system_prompt=system_prompt)
        self.hooks = hooks or []
        self.max_steps = max(1, max_steps)
        self.stream = stream

    def _call_llm(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
    ) -> LLMResponse:
        if not self.stream:
            return self.llm.chat(messages=messages, tools=tools)

        final_response: LLMResponse | None = None
        for event in self.llm.chat_stream(messages=messages, tools=tools):
            for hook in self.hooks:
                hook.on_llm_stream_event(event)
            if event.type == "done" and event.response is not None:
                final_response = event.response

        if final_response is None:
            return LLMResponse()
        return final_response

    def run(self, user_input: str) -> AgentResult:
        """Execute a single user turn through the Reason -> Act -> Observe loop."""
        self.memory.add(Message(role="user", content=user_input))
        total_usage = Usage()
        tool_schemas = self.tools.to_openai_tools()

        for step in range(1, self.max_steps + 1):
            for hook in self.hooks:
                hook.on_step_start(step)

            messages = self.memory.get_messages()
            for hook in self.hooks:
                hook.before_llm_call(messages)

            response = self._call_llm(
                messages=messages,
                tools=tool_schemas if tool_schemas else None,
            )
            total_usage.add(response.usage)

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

            # Execute each requested tool call and feed results back into memory
            for tool_call in response.tool_calls:
                allowed = all(hook.before_tool_call(tool_call) for hook in self.hooks)
                if not allowed:
                    result = ToolResult(
                        tool_call_id=tool_call.id,
                        name=tool_call.name,
                        output=(
                            f"Tool call '{tool_call.name}' was rejected by user/policy hook."
                        ),
                        is_error=True,
                    )
                else:
                    result = self.tools.execute(tool_call)

                for hook in self.hooks:
                    hook.after_tool_call(tool_call, result)

                self.memory.add(
                    Message(
                        role="tool",
                        content=result.output,
                        tool_call_id=result.tool_call_id,
                        name=result.name,
                    )
                )

        return AgentResult(
            content=(
                f"[Reached max_steps={self.max_steps} before obtaining a final answer.]"
            ),
            steps=self.max_steps,
            usage=total_usage,
            stopped_by_max_steps=True,
        )

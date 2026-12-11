"""Multi-Agent orchestration via Sub-Agent-as-a-Tool (`delegate_task`).

Each delegated sub-agent runs inside:
  - an isolated SessionMemory (prevents intermediate tool logs from polluting parent context)
  - a role-scoped ToolRegistry (e.g. read-only researcher vs full coder)
  - an optional dedicated LLM client (e.g. fast/cheap model for research, strong model for orchestration)
  - a strict recursion depth guard (`max_depth`) with automatic `current_depth + 1` propagation
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any

from small_agent.core.agent import Agent
from small_agent.core.hooks import AgentHooks, TraceHook
from small_agent.llm.base import BaseLLMClient
from small_agent.memory.session import SessionMemory
from small_agent.schema import ToolCall, ToolResult, Usage
from small_agent.tools.base import BaseTool, ToolRegistry


@dataclass
class SubAgentSpec:
    """Defines a specialized sub-agent role."""

    role: str
    description: str
    system_prompt: str
    allowed_tools: list[str] | None = None
    llm: BaseLLMClient | None = None
    max_steps: int = 20
    allow_delegation: bool = True


@dataclass
class SubAgentRunRecord:
    """Telemetry recorded for a single sub-agent execution."""

    role: str
    task: str
    steps: int
    depth: int = 1
    usage: Usage = field(default_factory=Usage)
    tool_names: list[str] = field(default_factory=list)
    stopped_by_max_steps: bool = False
    output_preview: str = ""


class SubAgentConsoleHook(AgentHooks):
    """Depth-indented logger distinguishing sub-agent steps from the main agent."""

    def __init__(self, role: str, depth: int = 1, preview_chars: int = 160) -> None:
        self.role = role
        self.depth = max(1, depth)
        self.indent = "  " * self.depth
        self.preview_chars = preview_chars

    def on_step_start(self, step: int) -> None:
        print(f"{self.indent}\033[90m[Sub:{self.role} d={self.depth} | Step {step}]\033[0m")

    def before_tool_call(self, tool_call: ToolCall) -> bool:
        args_str = json.dumps(tool_call.arguments, ensure_ascii=False)
        print(f"{self.indent}\033[33m[Sub:{self.role} Tool]\033[0m {tool_call.name}({args_str})")
        return True

    def after_tool_call(self, tool_call: ToolCall, result: ToolResult) -> None:
        color = "\033[31m" if result.is_error else "\033[32m"
        preview = result.output.replace("\n", " \\n ")
        if len(preview) > self.preview_chars:
            preview = preview[: self.preview_chars] + "..."
        print(f"{self.indent}{color}[Sub:{self.role} Result]\033[0m {tool_call.name} -> {preview}")


def create_default_subagent_specs(
    researcher_llm: BaseLLMClient | None = None,
    coder_llm: BaseLLMClient | None = None,
    max_steps: int = 20,
) -> list[SubAgentSpec]:
    """Return two classic built-in roles: read-only `researcher` and workspace `coder`."""
    steps = max(1, max_steps)
    return [
        SubAgentSpec(
            role="researcher",
            description=(
                "Read-only codebase/workspace investigator. Best for scanning directories, "
                "reading multiple files, and returning a concise factual summary without "
                "modifying any files."
            ),
            system_prompt=(
                "You are a focused read-only researcher sub-agent. "
                "Inspect the workspace thoroughly using your read-only tools and return a "
                "concise, accurate report directly answering the delegated task, citing "
                "exact file paths and line details where helpful."
            ),
            allowed_tools=[
                "list_dir",
                "find_files",
                "grep_search",
                "read_file",
                "recall",
                "load_skill",
            ],
            llm=researcher_llm,
            max_steps=steps,
            allow_delegation=True,
        ),
        SubAgentSpec(
            role="coder",
            description=(
                "Focused implementation worker with file read/write and shell tools. "
                "Best for self-contained coding, editing, and running tests."
            ),
            system_prompt=(
                "You are a focused coding worker sub-agent. "
                "Implement the delegated task cleanly inside the workspace, verify your "
                "changes by running commands/tests when appropriate, and report back "
                "concisely with the files modified and verification results."
            ),
            allowed_tools=[
                "list_dir",
                "find_files",
                "grep_search",
                "read_file",
                "write_file",
                "edit_file",
                "run_shell",
                "recall",
                "load_skill",
            ],
            llm=coder_llm,
            max_steps=steps,
            allow_delegation=True,
        ),
    ]


class DelegateTaskTool(BaseTool):
    """Wraps specialized Sub-Agents as a single `delegate_task` BaseTool."""

    name = "delegate_task"

    def __init__(
        self,
        default_llm: BaseLLMClient,
        parent_tools: ToolRegistry,
        specs: list[SubAgentSpec] | None = None,
        max_depth: int = 1,
        current_depth: int = 0,
        log_to_console: bool = False,
        extra_hooks: list[AgentHooks] | None = None,
        shared_runs: list[SubAgentRunRecord] | None = None,
        runs_lock: threading.Lock | None = None,
    ) -> None:
        self.default_llm = default_llm
        self.parent_tools = parent_tools
        self._spec_list = list(specs) if specs is not None else create_default_subagent_specs()
        self.specs = {s.role: s for s in self._spec_list}
        self.max_depth = max(1, max_depth)
        self.current_depth = max(0, current_depth)
        self.log_to_console = log_to_console
        self.extra_hooks = extra_hooks or []
        self.runs: list[SubAgentRunRecord] = shared_runs if shared_runs is not None else []
        self._runs_lock = runs_lock if runs_lock is not None else threading.Lock()

        role_lines = [f"- {s.role}: {s.description}" for s in self.specs.values()]
        roles_text = "\n".join(role_lines)
        self.description = (
            "Delegate a focused sub-task to a specialized sub-agent running in an isolated "
            "context. The sub-agent cannot see your main conversation history, so include "
            "all required background, target paths, and expected output format in `task`.\n"
            f"Available roles:\n{roles_text}"
        )
        self.parameters = {
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "enum": list(self.specs.keys()),
                    "description": "Which specialized sub-agent role to invoke.",
                },
                "task": {
                    "type": "string",
                    "description": "Clear, self-contained task description and expected deliverable.",
                },
                "context": {
                    "type": "string",
                    "description": "Optional extra background, constraints, or file hints.",
                },
            },
            "required": ["role", "task"],
        }

    @property
    def total_usage(self) -> Usage:
        total = Usage()
        with self._runs_lock:
            for rec in self.runs:
                total.add(rec.usage)
        return total

    def is_concurrency_safe(self, arguments: dict[str, Any] | None = None) -> bool:
        """Allow parallel delegation when the targeted role only has read-only tools."""
        if not arguments or "role" not in arguments:
            return False
        spec = self.specs.get(str(arguments["role"]))
        if spec is None or spec.allowed_tools is None:
            return False
        # Nested delegation could invoke a mutating role, so keep nested levels serial
        if spec.allow_delegation and self.current_depth + 1 < self.max_depth:
            return False
        for tool_name in spec.allowed_tools:
            tool = self.parent_tools.get(tool_name)
            if tool is not None and not tool.is_read_only:
                return False
        return True

    def _build_sub_registry(self, spec: SubAgentSpec) -> ToolRegistry:
        sub_registry = ToolRegistry(
            max_output_chars=self.parent_tools.max_output_chars,
            offload_dir=self.parent_tools.offload_dir,
            workspace_dir=self.parent_tools.workspace_dir,
        )
        # Never expose parent's `update_plan` or raw `delegate_task` directly
        forbidden = {"update_plan", self.name}

        if spec.allowed_tools is not None:
            for tool_name in spec.allowed_tools:
                if tool_name in forbidden:
                    continue
                tool = self.parent_tools.get(tool_name)
                if tool is not None:
                    sub_registry.register(tool)
        else:
            for tool_name in self.parent_tools.list_names():
                if tool_name in forbidden:
                    continue
                tool = self.parent_tools.get(tool_name)
                if tool is not None:
                    sub_registry.register(tool)

        # If nested delegation is allowed and depth budget remains, register a
        # fresh child DelegateTaskTool with `current_depth + 1` sharing `self.runs`.
        next_depth = self.current_depth + 1
        if spec.allow_delegation and next_depth < self.max_depth:
            child_delegate = DelegateTaskTool(
                default_llm=self.default_llm,
                parent_tools=self.parent_tools,
                specs=self._spec_list,
                max_depth=self.max_depth,
                current_depth=next_depth,
                log_to_console=self.log_to_console,
                extra_hooks=self.extra_hooks,
                shared_runs=self.runs,
                runs_lock=self._runs_lock,
            )
            sub_registry.register(child_delegate)

        return sub_registry

    def execute(self, role: str, task: str, context: str = "") -> str:
        if self.current_depth >= self.max_depth:
            raise RuntimeError(
                f"Sub-agent delegation blocked: reached max_depth={self.max_depth}."
            )

        spec = self.specs.get(role)
        if spec is None:
            available = ", ".join(sorted(self.specs))
            raise ValueError(f"Unknown sub-agent role '{role}'. Available roles: {available}")

        sub_depth = self.current_depth + 1
        sub_registry = self._build_sub_registry(spec)
        sub_llm = spec.llm or self.default_llm
        sub_memory = SessionMemory(system_prompt=spec.system_prompt)
        trace = TraceHook()

        hooks: list[AgentHooks] = [trace, *self.extra_hooks]
        if self.log_to_console:
            hooks.append(SubAgentConsoleHook(role=role, depth=sub_depth))

        sub_agent = Agent(
            llm=sub_llm,
            tools=sub_registry,
            memory=sub_memory,
            hooks=hooks,
            max_steps=spec.max_steps,
            stream=False,
        )

        full_prompt = task.strip()
        if context.strip():
            full_prompt = f"Context:\n{context.strip()}\n\nTask:\n{full_prompt}"

        result = sub_agent.run(full_prompt)
        record = SubAgentRunRecord(
            role=role,
            task=task.strip(),
            steps=result.steps,
            depth=sub_depth,
            usage=result.usage,
            tool_names=list(trace.tool_names),
            stopped_by_max_steps=result.stopped_by_max_steps,
            output_preview=result.content[:200],
        )
        with self._runs_lock:
            self.runs.append(record)

        header = (
            f"[Sub-Agent: {role} | depth={sub_depth}/{self.max_depth} | "
            f"steps={result.steps}/{spec.max_steps} | "
            f"tokens={result.usage.total_tokens}"
            f"{' | max_steps_reached' if result.stopped_by_max_steps else ''}]"
        )
        return f"{header}\n{result.content}"

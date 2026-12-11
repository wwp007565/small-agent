"""Agent core execution engine, lifecycle hooks, and sub-agent orchestration."""

from small_agent.core.agent import Agent, AgentResult
from small_agent.core.hooks import (
    AgentHooks,
    ApprovalHook,
    ConsoleLoggerHook,
    LoopAbortError,
    LoopGuardHook,
    TraceHook,
)
from small_agent.core.subagent import (
    DelegateTaskTool,
    SubAgentConsoleHook,
    SubAgentRunRecord,
    SubAgentSpec,
    create_default_subagent_specs,
)
from small_agent.core.trace_viewer import (
    parse_trace_jsonl,
    render_trace_dir,
    render_trace_file,
    render_trace_html,
)

__all__ = [
    "Agent",
    "AgentHooks",
    "AgentResult",
    "ApprovalHook",
    "ConsoleLoggerHook",
    "DelegateTaskTool",
    "LoopAbortError",
    "LoopGuardHook",
    "SubAgentConsoleHook",
    "SubAgentRunRecord",
    "SubAgentSpec",
    "TraceHook",
    "create_default_subagent_specs",
    "parse_trace_jsonl",
    "render_trace_dir",
    "render_trace_file",
    "render_trace_html",
]

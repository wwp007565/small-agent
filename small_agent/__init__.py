"""small_agent: A minimal, extensible LLM Agent framework for learning."""

from small_agent.core.agent import Agent, AgentResult
from small_agent.core.checkpoints import (
    Checkpoint,
    CheckpointHook,
    CheckpointManager,
    FileSnapshot,
)
from small_agent.core.hooks import (
    AgentHooks,
    ApprovalHook,
    ConsoleLoggerHook,
    LoopAbortError,
    LoopGuardHook,
    TraceHook,
)
from small_agent.core.permissions import PermissionPolicy, PermissionResult
from small_agent.core.subagent import (
    DelegateTaskTool,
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
from small_agent.llm.base import BaseLLMClient
from small_agent.llm.openai_compat import LLMError, OpenAICompatClient
from small_agent.llm.resilient import CircuitBreaker, ResilientLLMClient, RetryPolicy
from small_agent.memory.compacting import CompactingMemory
from small_agent.memory.long_term import LongTermMemoryStore, register_memory_tools
from small_agent.memory.session import BaseMemory, SessionMemory
from small_agent.schema import (
    LLMResponse,
    Message,
    StreamEvent,
    ToolCall,
    ToolCallStreamAssembler,
    ToolResult,
    Usage,
)
from small_agent.skills import (
    LoadSkillTool,
    SkillMeta,
    SkillRegistry,
    parse_frontmatter,
)
from small_agent.tools.base import BaseTool, ToolRegistry
from small_agent.tools.builtin import (
    EditFileTool,
    FindFilesTool,
    GrepSearchTool,
)
from small_agent.tools.mcp import (
    BaseMCPClient,
    MCPError,
    MCPManager,
    MCPServerConfig,
    MCPTool,
    StdioMCPClient,
    StreamableHTTPMCPClient,
    create_mcp_client,
)
from small_agent.tools.planning import PlanStep, PlanStore, UpdatePlanTool

__all__ = [
    "Agent",
    "AgentHooks",
    "AgentResult",
    "ApprovalHook",
    "BaseLLMClient",
    "BaseMCPClient",
    "BaseMemory",
    "BaseTool",
    "Checkpoint",
    "CheckpointHook",
    "CheckpointManager",
    "CircuitBreaker",
    "CompactingMemory",
    "ConsoleLoggerHook",
    "DelegateTaskTool",
    "EditFileTool",
    "FileSnapshot",
    "FindFilesTool",
    "GrepSearchTool",
    "LLMError",
    "LLMResponse",
    "LoadSkillTool",
    "LongTermMemoryStore",
    "LoopAbortError",
    "LoopGuardHook",
    "MCPError",
    "MCPManager",
    "MCPServerConfig",
    "MCPTool",
    "Message",
    "OpenAICompatClient",
    "PermissionPolicy",
    "PermissionResult",
    "PlanStep",
    "PlanStore",
    "ResilientLLMClient",
    "RetryPolicy",
    "SessionMemory",
    "SkillMeta",
    "SkillRegistry",
    "StdioMCPClient",
    "StreamEvent",
    "StreamableHTTPMCPClient",
    "SubAgentRunRecord",
    "SubAgentSpec",
    "ToolCall",
    "ToolCallStreamAssembler",
    "ToolResult",
    "ToolRegistry",
    "TraceHook",
    "UpdatePlanTool",
    "Usage",
    "create_default_subagent_specs",
    "create_mcp_client",
    "parse_frontmatter",
    "parse_trace_jsonl",
    "register_memory_tools",
    "render_trace_dir",
    "render_trace_file",
    "render_trace_html",
]

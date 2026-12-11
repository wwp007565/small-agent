"""Tool abstractions, registry, built-in Coding Agent tools, planning, and MCP adapters."""

from small_agent.tools.base import BaseTool, FunctionTool, ToolRegistry
from small_agent.tools.builtin import (
    EditFileTool,
    FindFilesTool,
    GrepSearchTool,
    ListDirTool,
    ReadFileTool,
    RunShellTool,
    WriteFileTool,
    create_default_registry,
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
    "BaseMCPClient",
    "BaseTool",
    "EditFileTool",
    "FindFilesTool",
    "FunctionTool",
    "GrepSearchTool",
    "ListDirTool",
    "MCPError",
    "MCPManager",
    "MCPServerConfig",
    "MCPTool",
    "PlanStep",
    "PlanStore",
    "ReadFileTool",
    "RunShellTool",
    "StdioMCPClient",
    "StreamableHTTPMCPClient",
    "ToolRegistry",
    "UpdatePlanTool",
    "WriteFileTool",
    "create_default_registry",
    "create_mcp_client",
]

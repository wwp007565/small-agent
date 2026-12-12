"""Minimal zero-dependency Web UI (HTTP + SSE streaming backend & single-page frontend)."""

from small_agent.web.server import (
    AgentWebHTTPServer,
    WebApprovalHook,
    WebEventHook,
    WebSessionService,
    format_sse,
)

__all__ = [
    "AgentWebHTTPServer",
    "WebApprovalHook",
    "WebEventHook",
    "WebSessionService",
    "format_sse",
]

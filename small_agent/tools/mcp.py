"""Zero-dependency MCP (Model Context Protocol) clients and ToolRegistry adapter.

Supports two standard MCP transports using only the Python standard library:
  1. Stdio (`StdioMCPClient`)           - local subprocess over stdin/stdout JSON-RPC 2.0
  2. Streamable HTTP (`StreamableHTTPMCPClient`) - remote HTTP POST (JSON or SSE) + Mcp-Session-Id

Bridges any MCP server's tools into small-agent's `BaseTool` / `ToolRegistry` without
modifying the core Agent loop, LLM client, Memory, or Hook layers.
"""

from __future__ import annotations

import json
import os
import re
import select
import subprocess
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from small_agent.tools.base import BaseTool, ToolRegistry

MCP_PROTOCOL_VERSION = "2025-03-26"


class MCPError(RuntimeError):
    """Raised when an MCP server connection, protocol exchange, or tool call fails."""


def _sanitize_tool_name(name: str) -> str:
    """Normalize tool name to match OpenAI-compatible `^[a-zA-Z0-9_-]+$` rules."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    return cleaned or "mcp_tool"


@dataclass
class MCPServerConfig:
    """Configuration for a single Stdio or Streamable HTTP MCP server."""

    name: str
    # Stdio transport fields
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    # Streamable HTTP transport fields
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    # Shared options
    transport: str = "auto"  # "auto" | "stdio" | "http" | "streamable_http"
    timeout: float = 30.0
    prefix_tools: bool = True

    @property
    def resolved_transport(self) -> str:
        t = self.transport.lower().strip()
        if t in ("http", "streamable_http", "streamable-http"):
            return "http"
        if t == "stdio":
            return "stdio"
        if self.url:
            return "http"
        if self.command:
            return "stdio"
        raise MCPError(
            f"MCP server '{self.name}' must specify either 'command' (stdio) or 'url' (http)."
        )


class BaseMCPClient(ABC):
    """Shared MCP JSON-RPC 2.0 protocol operations across transports."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._next_id = 1
        self.server_info: dict[str, Any] = {}
        self.capabilities: dict[str, Any] = {}

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        """Whether the transport session is currently open."""

    @abstractmethod
    def connect(self) -> None:
        """Establish transport connection and complete the `initialize` handshake."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying resources (subprocess or HTTP session)."""

    @abstractmethod
    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a JSON-RPC request and return its `result` object."""

    @abstractmethod
    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a JSON-RPC notification (no `id`, no response expected)."""

    def _alloc_id(self) -> int:
        req_id = self._next_id
        self._next_id += 1
        return req_id

    def _perform_handshake(self) -> None:
        init_result = self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "small-agent", "version": "0.2.0"},
            },
        )
        self.server_info = init_result.get("serverInfo") or {}
        self.capabilities = init_result.get("capabilities") or {}
        self._notify("notifications/initialized")

    def list_tools(self) -> list[dict[str, Any]]:
        """Discover all tools exposed by the server (handling optional cursor pagination)."""
        tools: list[dict[str, Any]] = []
        cursor: str | None = None

        while True:
            params: dict[str, Any] = {}
            if cursor is not None:
                params["cursor"] = cursor
            result = self._request("tools/list", params)
            batch = result.get("tools") or []
            if isinstance(batch, list):
                tools.extend(batch)
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Invoke a remote MCP tool and normalize its content blocks into text."""
        result = self._request(
            "tools/call",
            {
                "name": name,
                "arguments": arguments or {},
            },
        )
        content_blocks = result.get("content") or []
        parts: list[str] = []
        for block in content_blocks:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(str(block.get("text", "")))
            elif btype == "resource":
                res = block.get("resource") or {}
                text = res.get("text") or res.get("uri") or json.dumps(res, ensure_ascii=False)
                parts.append(str(text))
            elif btype == "image":
                mime = block.get("mimeType", "image/*")
                parts.append(f"[image: {mime}]")
            else:
                parts.append(json.dumps(block, ensure_ascii=False))

        text_output = "\n".join(parts).strip()
        if result.get("isError"):
            raise MCPError(text_output or f"MCP tool '{name}' returned an error.")
        return text_output or "(empty tool response)"

    @staticmethod
    def _unwrap_rpc_result(method: str, msg: dict[str, Any]) -> dict[str, Any]:
        if "error" in msg and msg["error"] is not None:
            err = msg["error"]
            if isinstance(err, dict):
                code = err.get("code")
                emsg = err.get("message", str(err))
                raise MCPError(f"MCP error ({code}) on {method}: {emsg}")
            raise MCPError(f"MCP error on {method}: {err}")
        result = msg.get("result")
        return result if isinstance(result, dict) else {"value": result}

    def __enter__(self) -> BaseMCPClient:
        self.connect()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class StdioMCPClient(BaseMCPClient):
    """JSON-RPC 2.0 MCP client communicating with a local subprocess over stdin/stdout."""

    def __init__(self, config: MCPServerConfig) -> None:
        super().__init__(config)
        self._proc: subprocess.Popen[str] | None = None

    @property
    def is_connected(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def connect(self) -> None:
        if self.is_connected:
            return
        if not self.config.command:
            raise MCPError(f"Stdio MCP server '{self.config.name}' is missing 'command'.")

        env = os.environ.copy()
        if self.config.env:
            env.update(self.config.env)

        cmd = [self.config.command, *self.config.args]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
                cwd=self.config.cwd,
            )
        except OSError as exc:
            raise MCPError(
                f"Failed to start MCP server '{self.config.name}' ({cmd}): {exc}"
            ) from exc

        try:
            self._perform_handshake()
        except Exception:
            self.close()
            raise

    def _send(self, message: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise MCPError(f"MCP server '{self.config.name}' is not connected.")
        line = json.dumps(message, ensure_ascii=False) + "\n"
        try:
            self._proc.stdin.write(line)
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            stderr_hint = self._read_stderr_nonblocking()
            raise MCPError(
                f"Broken pipe writing to MCP server '{self.config.name}'. {stderr_hint}"
            ) from exc

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send(payload)

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._alloc_id()
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params
        self._send(payload)

        deadline = time.monotonic() + self.config.timeout
        while True:
            msg = self._read_message(deadline)
            if "id" not in msg or msg["id"] != req_id:
                continue
            return self._unwrap_rpc_result(method, msg)

    def _read_message(self, deadline: float) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise MCPError(f"MCP server '{self.config.name}' is not connected.")

        stdout = self._proc.stdout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MCPError(
                    f"Timed out after {self.config.timeout}s waiting for MCP server '{self.config.name}'."
                )

            ready, _, _ = select.select([stdout], [], [], remaining)
            if not ready:
                raise MCPError(
                    f"Timed out after {self.config.timeout}s waiting for MCP server '{self.config.name}'."
                )

            raw_line = stdout.readline()
            if raw_line == "":
                stderr_hint = self._read_stderr_nonblocking()
                raise MCPError(
                    f"MCP server '{self.config.name}' closed stdout unexpectedly. {stderr_hint}"
                )

            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data

    def _read_stderr_nonblocking(self) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        chunks: list[str] = []
        try:
            while True:
                ready, _, _ = select.select([self._proc.stderr], [], [], 0.05)
                if not ready:
                    break
                line = self._proc.stderr.readline()
                if not line:
                    break
                chunks.append(line.rstrip())
                if len(chunks) >= 8:
                    break
        except Exception:
            pass
        return ("stderr: " + " | ".join(chunks)) if chunks else ""

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return

        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass

        if proc.poll() is None:
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.5)

        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe and not pipe.closed:
                    pipe.close()
            except Exception:
                pass


class StreamableHTTPMCPClient(BaseMCPClient):
    """MCP Streamable HTTP client (spec 2025-03-26) built on Python stdlib.

    Supports:
      - HTTP POST JSON-RPC requests accepting both `application/json` and `text/event-stream`
      - Automatic `Mcp-Session-Id` header capture & propagation
      - `HTTP 202 Accepted` notifications
      - Best-effort `HTTP DELETE` session termination on `close()`
    """

    def __init__(self, config: MCPServerConfig) -> None:
        super().__init__(config)
        self.session_id: str | None = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if self._connected:
            return
        if not self.config.url:
            raise MCPError(f"HTTP MCP server '{self.config.name}' is missing 'url'.")
        self._connected = True
        try:
            self._perform_handshake()
        except Exception:
            self._connected = False
            self.session_id = None
            raise

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        headers.update(self.config.headers)
        return headers

    def _capture_session_id(self, resp: Any) -> None:
        headers = getattr(resp, "headers", None)
        if headers is None:
            return
        sid = headers.get("Mcp-Session-Id") or headers.get("mcp-session-id")
        if sid:
            self.session_id = str(sid).strip()

    def _post_jsonrpc(self, payload: dict[str, Any]) -> Any:
        req = urllib.request.Request(
            url=self.config.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self._build_headers(),
            method="POST",
        )
        try:
            return urllib.request.urlopen(req, timeout=self.config.timeout)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise MCPError(
                f"HTTP {exc.code} from MCP server '{self.config.name}' ({self.config.url}): "
                f"{err_body or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise MCPError(
                f"Network error calling MCP server '{self.config.name}' ({self.config.url}): "
                f"{exc.reason}"
            ) from exc

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        with self._post_jsonrpc(payload) as resp:
            self._capture_session_id(resp)
            # Notifications typically return HTTP 202 Accepted with an empty body
            resp.read()

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._alloc_id()
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        with self._post_jsonrpc(payload) as resp:
            self._capture_session_id(resp)
            headers = getattr(resp, "headers", None)
            content_type = (
                str(headers.get("Content-Type", "")).lower() if headers is not None else ""
            )

            if "text/event-stream" in content_type:
                msg = self._read_sse_response(resp, req_id, method)
                return self._unwrap_rpc_result(method, msg)

            raw_body = resp.read().decode("utf-8", errors="replace").strip()
            if not raw_body:
                raise MCPError(
                    f"Empty response from MCP server '{self.config.name}' on {method}."
                )
            try:
                data = json.loads(raw_body)
            except json.JSONDecodeError as exc:
                raise MCPError(
                    f"Invalid JSON from MCP server '{self.config.name}': {raw_body[:300]}"
                ) from exc

            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("id") == req_id:
                        return self._unwrap_rpc_result(method, item)
                raise MCPError(
                    f"JSON-RPC batch from '{self.config.name}' did not contain id={req_id}."
                )

            if not isinstance(data, dict):
                raise MCPError(
                    f"Unexpected JSON-RPC response type from '{self.config.name}': {type(data).__name__}"
                )
            return self._unwrap_rpc_result(method, data)

    def _read_sse_response(
        self, resp: Any, req_id: int, method: str
    ) -> dict[str, Any]:
        """Parse an SSE stream and return the JSON-RPC message matching `req_id`."""
        data_lines: list[str] = []

        def _flush_event() -> dict[str, Any] | None:
            if not data_lines:
                return None
            raw = "\n".join(data_lines).strip()
            data_lines.clear()
            if not raw or raw == "[DONE]":
                return None
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, dict) and parsed.get("id") == req_id:
                return parsed
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict) and item.get("id") == req_id:
                        return item
            return None

        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                matched = _flush_event()
                if matched is not None:
                    return matched
                continue
            if line.startswith(":"):
                continue
            if line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip())

        matched = _flush_event()
        if matched is not None:
            return matched
        raise MCPError(
            f"SSE stream from MCP server '{self.config.name}' ended without response for "
            f"{method} (id={req_id})."
        )

    def close(self) -> None:
        sid = self.session_id
        self.session_id = None
        self._connected = False
        if not sid or not self.config.url:
            return

        # Best-effort session termination per Streamable HTTP spec
        headers = {
            "Mcp-Session-Id": sid,
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        }
        headers.update(self.config.headers)
        req = urllib.request.Request(
            url=self.config.url,
            headers=headers,
            method="DELETE",
        )
        try:
            with urllib.request.urlopen(req, timeout=min(self.config.timeout, 5.0)):
                pass
        except Exception:
            # Servers may return 405 Method Not Allowed or already be closed
            pass


def create_mcp_client(config: MCPServerConfig) -> BaseMCPClient:
    """Instantiate the appropriate MCP client for `config` (Stdio or Streamable HTTP)."""
    if config.resolved_transport == "http":
        return StreamableHTTPMCPClient(config)
    return StdioMCPClient(config)


class MCPTool(BaseTool):
    """Adapter wrapping a single discovered MCP tool as a native `BaseTool`."""

    def __init__(
        self,
        client: BaseMCPClient,
        server_name: str,
        remote_name: str,
        description: str,
        input_schema: dict[str, Any] | None = None,
        prefix_tools: bool = True,
    ) -> None:
        self.client = client
        self.server_name = server_name
        self.remote_name = remote_name
        raw_name = f"{server_name}__{remote_name}" if prefix_tools else remote_name
        self.name = _sanitize_tool_name(raw_name)
        desc = description.strip() if description else f"MCP tool '{remote_name}'"
        self.description = f"[MCP:{server_name}] {desc}"
        self.parameters = input_schema or {"type": "object", "properties": {}}

    def execute(self, **kwargs: Any) -> str:
        return self.client.call_tool(self.remote_name, kwargs)


class MCPManager:
    """Manages multiple Stdio and Streamable HTTP MCP servers from `mcp_servers.json`."""

    def __init__(self, configs: list[MCPServerConfig]) -> None:
        self.configs = configs
        self.clients: dict[str, BaseMCPClient] = {}
        self.registered_tools: dict[str, list[str]] = {}

    @classmethod
    def from_config_file(
        cls, config_path: str | Path, base_dir: str | Path | None = None
    ) -> MCPManager:
        """Load servers from a standard `{\"mcpServers\": {...}}` JSON config file."""
        path = Path(config_path).resolve()
        raw = json.loads(path.read_text(encoding="utf-8"))
        servers = raw.get("mcpServers")
        if not isinstance(servers, dict):
            raise MCPError(f"Invalid MCP config '{path}': missing 'mcpServers' object.")

        default_cwd = str(Path(base_dir).resolve()) if base_dir is not None else str(path.parent)
        configs: list[MCPServerConfig] = []
        for name, spec in servers.items():
            if not isinstance(spec, dict) or spec.get("disabled"):
                continue
            command = str(spec.get("command", "") or "")
            url = str(spec.get("url", "") or "")
            transport = str(spec.get("transport", "auto") or "auto")
            if not command and not url:
                raise MCPError(
                    f"MCP server '{name}' must specify either 'command' (stdio) or 'url' (http)."
                )
            configs.append(
                MCPServerConfig(
                    name=str(name),
                    command=command,
                    args=[str(a) for a in spec.get("args", [])],
                    env={str(k): str(v) for k, v in spec["env"].items()}
                    if isinstance(spec.get("env"), dict)
                    else None,
                    cwd=str(spec["cwd"]) if spec.get("cwd") else default_cwd,
                    url=url,
                    headers={str(k): str(v) for k, v in spec["headers"].items()}
                    if isinstance(spec.get("headers"), dict)
                    else {},
                    transport=transport,
                    timeout=float(spec.get("timeout", 30.0)),
                    prefix_tools=bool(spec.get("prefixTools", True)),
                )
            )
        return cls(configs)

    def connect_and_register(self, registry: ToolRegistry) -> dict[str, list[str]]:
        """Connect every configured server and register its tools into `registry`."""
        for cfg in self.configs:
            client = create_mcp_client(cfg)
            client.connect()
            self.clients[cfg.name] = client

            tool_names: list[str] = []
            for spec in client.list_tools():
                adapter = MCPTool(
                    client=client,
                    server_name=cfg.name,
                    remote_name=str(spec["name"]),
                    description=str(spec.get("description", "")),
                    input_schema=spec.get("inputSchema"),
                    prefix_tools=cfg.prefix_tools,
                )
                registry.register(adapter)
                tool_names.append(adapter.name)
            self.registered_tools[cfg.name] = tool_names
        return dict(self.registered_tools)

    def close(self) -> None:
        for client in self.clients.values():
            client.close()
        self.clients.clear()

    def __enter__(self) -> MCPManager:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

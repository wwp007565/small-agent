#!/usr/bin/env python3
"""Minimal zero-dependency Streamable HTTP MCP Server (spec 2025-03-26) for learning.

Reuses the tools from `demo_server.py` (`calculate`, `get_weather`) and demonstrates:
  - `POST /mcp` JSON-RPC 2.0 handling
  - `Mcp-Session-Id` session management + `DELETE /mcp` session termination
  - Returning `application/json` (for `initialize`, `tools/list`, `calculate`)
  - Returning `text/event-stream` SSE with a progress notification + final result (for `get_weather`)
  - Optional Bearer token auth (`--token secret123`)

Usage:
    python3 mcp_examples/demo_http_server.py --port 8765
    # Then connect small-agent via an mcp_servers.json entry:
    # "remote_demo": {"url": "http://127.0.0.1:8765/mcp"}
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Allow importing sibling `demo_server.py` regardless of working directory
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from demo_server import TOOLS, _handle_tool_call  # noqa: E402

PROTOCOL_VERSION = "2025-03-26"


class StreamableMCPHTTPServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        auth_token: str | None = None,
    ) -> None:
        super().__init__(server_address, StreamableMCPHandler)
        self.auth_token = auth_token
        self.sessions: set[str] = set()


class StreamableMCPHandler(BaseHTTPRequestHandler):
    server: StreamableMCPHTTPServer  # type: ignore[assignment]

    def _check_auth(self) -> bool:
        expected = self.server.auth_token
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {expected}":
            return True
        self._send_json(401, {"error": "Unauthorized"})
        return False

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _send_sse(
        self,
        events: list[dict[str, Any]],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        chunks = [
            f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
            for ev in events
        ]
        body = b"".join(chunks)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/mcp":
            self._send_json(404, {"error": "Not found. Use POST /mcp"})
            return
        if not self._check_auth():
            return

        length = int(self.headers.get("Content-Length", "0") or 0)
        raw_body = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            msg = json.loads(raw_body)
        except json.JSONDecodeError:
            self._send_json(
                400,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
            )
            return

        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notification (no id) -> 202 Accepted
        if req_id is None:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if method == "initialize":
            sid = uuid.uuid4().hex
            self.server.sessions.add(sid)
            self._send_json(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {
                            "name": "small-agent-demo-http-mcp",
                            "version": "0.1.0",
                        },
                    },
                },
                extra_headers={"Mcp-Session-Id": sid},
            )
            return

        sid = self.headers.get("Mcp-Session-Id", "").strip()
        if sid and sid not in self.server.sessions:
            self._send_json(404, {"error": "Unknown or expired Mcp-Session-Id"})
            return

        session_header = {"Mcp-Session-Id": sid} if sid else {}

        if method == "ping":
            self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": {}}, session_header)
        elif method == "tools/list":
            self._send_json(
                200,
                {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}},
                session_header,
            )
        elif method == "tools/call":
            tool_name = str(params.get("name", ""))
            result = _handle_tool_call(tool_name, params.get("arguments") or {})
            accept = (self.headers.get("Accept") or "").lower()
            # Demonstrate SSE response path on `get_weather` when client accepts event-stream
            if tool_name == "get_weather" and "text/event-stream" in accept:
                self._send_sse(
                    [
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/message",
                            "params": {"level": "info", "data": f"Looking up {tool_name}..."},
                        },
                        {"jsonrpc": "2.0", "id": req_id, "result": result},
                    ],
                    extra_headers=session_header,
                )
            else:
                self._send_json(
                    200,
                    {"jsonrpc": "2.0", "id": req_id, "result": result},
                    session_header,
                )
        else:
            self._send_json(
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                },
                session_header,
            )

    def do_DELETE(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != "/mcp":
            self._send_json(404, {"error": "Not found"})
            return
        if not self._check_auth():
            return
        sid = self.headers.get("Mcp-Session-Id", "").strip()
        self.server.sessions.discard(sid)
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stderr.write(f"[demo-http-mcp] {format % args}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo Streamable HTTP MCP Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--token", help="Optional Bearer token required in Authorization header")
    args = parser.parse_args()

    httpd = StreamableMCPHTTPServer((args.host, args.port), auth_token=args.token)
    print(f"Streamable HTTP MCP server listening on http://{args.host}:{args.port}/mcp", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down HTTP MCP server.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()

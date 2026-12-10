"""End-to-end tests for StdioMCPClient, MCPManager, MCPTool, and demo_server.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

from small_agent import (
    Agent,
    BaseLLMClient,
    LLMResponse,
    MCPError,
    MCPManager,
    MCPServerConfig,
    Message,
    StdioMCPClient,
    StreamableHTTPMCPClient,
    ToolCall,
    ToolRegistry,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEMO_SERVER = ROOT_DIR / "mcp_examples" / "demo_server.py"
EXAMPLE_CONFIG = ROOT_DIR / "mcp_servers.example.json"


class _QueueLLM(BaseLLMClient):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        return self._responses.pop(0)


class TestMCPIntegration(unittest.TestCase):
    def test_stdio_client_handshake_list_and_call(self) -> None:
        cfg = MCPServerConfig(
            name="demo",
            command=sys.executable,
            args=[str(DEMO_SERVER)],
        )
        with StdioMCPClient(cfg) as client:
            self.assertTrue(client.is_connected)
            self.assertEqual(client.server_info.get("name"), "small-agent-demo-mcp")

            tools = client.list_tools()
            names = [t["name"] for t in tools]
            self.assertEqual(names, ["calculate", "get_weather"])

            calc_out = client.call_tool("calculate", {"expression": "(17 + 25) * 2"})
            self.assertIn("84", calc_out)

            weather_out = client.call_tool("get_weather", {"city": "Shanghai"})
            self.assertIn("Shanghai", weather_out)

            with self.assertRaises(MCPError) as ctx:
                client.call_tool("get_weather", {"city": "Atlantis"})
            self.assertIn("Unknown city", str(ctx.exception))

        self.assertFalse(client.is_connected)

    def test_mcp_manager_loads_config_and_registers_into_agent(self) -> None:
        registry = ToolRegistry()
        with MCPManager.from_config_file(EXAMPLE_CONFIG, base_dir=ROOT_DIR) as mcp:
            mounted = mcp.connect_and_register(registry)
            self.assertIn("demo", mounted)
            self.assertEqual(mounted["demo"], ["demo__calculate", "demo__get_weather"])

            # Verify OpenAI tool schemas are valid and include MCP inputSchema
            schemas = {s["function"]["name"]: s for s in registry.to_openai_tools()}
            self.assertIn("demo__calculate", schemas)
            self.assertIn(
                "expression",
                schemas["demo__calculate"]["function"]["parameters"]["properties"],
            )

            # Run a real multi-step Agent loop: MCP error -> self-correction -> MCP success
            llm = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="c1",
                                name="demo__get_weather",
                                arguments={"city": "Mars"},
                            )
                        ]
                    ),
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="c2",
                                name="demo__get_weather",
                                arguments={"city": "Beijing"},
                            ),
                            ToolCall(
                                id="c3",
                                name="demo__calculate",
                                arguments={"expression": "12 * 9 / 5 + 32"},
                            ),
                        ]
                    ),
                    LLMResponse(content="Beijing is 12°C (53.6°F)."),
                ]
            )
            agent = Agent(llm=llm, tools=registry)
            result = agent.run("Check weather in Mars, or fallback to Beijing and convert to F.")

            self.assertEqual(result.steps, 3)
            self.assertIn("53.6", result.content)

            # Step 2 must have received the MCP error from step 1
            step2_tool_msgs = [m for m in llm.calls[1] if m.role == "tool"]
            self.assertEqual(len(step2_tool_msgs), 1)
            self.assertIn("Unknown city", step2_tool_msgs[0].content)

            # Step 3 must have received both MCP tool outputs
            step3_tool_msgs = [m for m in llm.calls[2] if m.role == "tool"]
            self.assertEqual(len(step3_tool_msgs), 3)
            self.assertIn("Beijing", step3_tool_msgs[1].content)
            self.assertIn("53.6", step3_tool_msgs[2].content)


class _FakeHTTPResponse:
    def __init__(
        self,
        body: bytes,
        headers: dict[str, str] | None = None,
        status: int = 200,
    ) -> None:
        self._body = body
        self.headers = headers or {}
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __iter__(self):
        return iter(self._body.splitlines(keepends=True))

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


class TestStreamableHTTPMCP(unittest.TestCase):
    def test_http_client_json_sse_session_and_delete(self) -> None:
        recorded: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            headers = {k.lower(): v for k, v in req.header_items()}
            method = req.get_method()
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            recorded.append({"method": method, "headers": headers, "body": body})

            if method == "DELETE":
                return _FakeHTTPResponse(b"", status=204)

            assert body is not None
            rpc_method = body.get("method")
            req_id = body.get("id")

            if rpc_method == "initialize":
                return _FakeHTTPResponse(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": "remote-mcp", "version": "1.0"},
                            },
                        }
                    ).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Mcp-Session-Id": "sess-xyz-123",
                    },
                )

            if rpc_method == "notifications/initialized":
                return _FakeHTTPResponse(b"", status=202)

            if rpc_method == "tools/list":
                return _FakeHTTPResponse(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "tools": [
                                    {
                                        "name": "get_weather",
                                        "description": "Get city weather",
                                        "inputSchema": {
                                            "type": "object",
                                            "properties": {"city": {"type": "string"}},
                                            "required": ["city"],
                                        },
                                    },
                                    {
                                        "name": "calculate",
                                        "description": "Eval math",
                                        "inputSchema": {
                                            "type": "object",
                                            "properties": {"expression": {"type": "string"}},
                                            "required": ["expression"],
                                        },
                                    },
                                ]
                            },
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )

            if rpc_method == "tools/call":
                tool_name = body["params"]["name"]
                if tool_name == "get_weather":
                    # Return SSE stream with an intermediate notification + final JSON-RPC response
                    sse_payload = (
                        ": ping\n\n"
                        + 'data: {"jsonrpc":"2.0","method":"notifications/message","params":{"data":"working"}}\n\n'
                        + f"data: {json.dumps({'jsonrpc': '2.0', 'id': req_id, 'result': {'content': [{'type': 'text', 'text': 'Shanghai: 18°C'}], 'isError': False}})}\n\n"
                    ).encode("utf-8")
                    return _FakeHTTPResponse(
                        sse_payload,
                        headers={"Content-Type": "text/event-stream; charset=utf-8"},
                    )
                if tool_name == "calculate":
                    return _FakeHTTPResponse(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "result": {
                                    "content": [{"type": "text", "text": "2+2 = 4"}],
                                    "isError": False,
                                },
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )

            raise AssertionError(f"Unexpected request: {method} {body}")

        cfg = MCPServerConfig(
            name="remote",
            url="https://mcp.example.com/mcp",
            headers={"Authorization": "Bearer secret-token"},
        )
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            with StreamableHTTPMCPClient(cfg) as client:
                self.assertTrue(client.is_connected)
                self.assertEqual(client.session_id, "sess-xyz-123")
                self.assertEqual(client.server_info["name"], "remote-mcp")

                tools = client.list_tools()
                self.assertEqual([t["name"] for t in tools], ["get_weather", "calculate"])

                # Exercises SSE response parsing (skipping comment & notification)
                weather = client.call_tool("get_weather", {"city": "Shanghai"})
                self.assertEqual(weather, "Shanghai: 18°C")

                # Exercises plain JSON response parsing
                calc = client.call_tool("calculate", {"expression": "2+2"})
                self.assertEqual(calc, "2+2 = 4")

        # Verify protocol headers, Mcp-Session-Id propagation, and DELETE teardown
        self.assertEqual(recorded[0]["headers"]["authorization"], "Bearer secret-token")
        self.assertIn("text/event-stream", recorded[0]["headers"]["accept"])
        self.assertEqual(recorded[1]["headers"]["mcp-session-id"], "sess-xyz-123")
        self.assertEqual(recorded[2]["headers"]["mcp-session-id"], "sess-xyz-123")
        self.assertEqual(recorded[-1]["method"], "DELETE")
        self.assertEqual(recorded[-1]["headers"]["mcp-session-id"], "sess-xyz-123")

    def test_mcp_manager_mounts_http_config_and_handles_http_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "mcp_servers.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "cloud": {
                                "url": "https://mcp.example.com/mcp",
                                "headers": {"X-Api-Key": "k1"},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            def fail_401(req: Any, timeout: float = 0) -> None:
                raise urllib.error.HTTPError(
                    url=req.full_url,
                    code=401,
                    msg="Unauthorized",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error":"Invalid token"}'),
                )

            with patch("urllib.request.urlopen", side_effect=fail_401):
                with MCPManager.from_config_file(cfg_path) as mcp:
                    with self.assertRaises(MCPError) as ctx:
                        mcp.connect_and_register(ToolRegistry())
                    self.assertIn("HTTP 401", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

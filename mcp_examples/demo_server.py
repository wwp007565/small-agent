#!/usr/bin/env python3
"""Minimal zero-dependency Stdio MCP Server for learning and local testing.

Implements the JSON-RPC 2.0 MCP handshake and tool endpoints:
  - initialize / notifications/initialized / ping
  - tools/list
  - tools/call (`calculate`, `get_weather`)

Run manually via `python3 mcp_examples/demo_server.py` or mount via:
  python3 cli.py --mcp-config mcp_servers.example.json
"""

from __future__ import annotations

import ast
import json
import operator
import sys
from typing import Any

PROTOCOL_VERSION = "2024-11-05"

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MOCK_WEATHER = {
    "beijing": "Beijing: 12°C, Clear, Wind 10 km/h",
    "北京": "北京：12°C，晴，微风 10 km/h",
    "shanghai": "Shanghai: 18°C, Partly Cloudy, Humidity 62%",
    "上海": "上海：18°C，多云，湿度 62%",
    "shenzhen": "Shenzhen: 24°C, Sunny, Humidity 70%",
    "深圳": "深圳：24°C，晴，湿度 70%",
    "tokyo": "Tokyo: 15°C, Light Rain",
    "san francisco": "San Francisco: 14°C, Foggy",
}


def _safe_eval_math(expression: str) -> float | int:
    """Safely evaluate basic arithmetic expressions via Python AST."""

    def _eval(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large (max 100)")
            return _BINARY_OPS[type(node.op)](left, right)
        raise ValueError(f"Unsupported expression element: {type(node).__name__}")

    tree = ast.parse(expression, mode="eval")
    return _eval(tree)


TOOLS = [
    {
        "name": "calculate",
        "description": "Safely evaluate a math expression (supports +, -, *, /, //, %, **, parentheses).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression, e.g. '(12 + 8) * 3.5'.",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "get_weather",
        "description": "Look up demo weather info for a city (Beijing/Shanghai/Shenzhen/Tokyo/San Francisco).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name in English or Chinese.",
                }
            },
            "required": ["city"],
        },
    },
]


def _handle_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "calculate":
        expr = str(arguments.get("expression", "")).strip()
        if not expr:
            return {
                "content": [{"type": "text", "text": "Missing required argument: expression"}],
                "isError": True,
            }
        try:
            value = _safe_eval_math(expr)
            return {
                "content": [{"type": "text", "text": f"{expr} = {value}"}],
                "isError": False,
            }
        except Exception as exc:
            return {
                "content": [{"type": "text", "text": f"Calculation error: {exc}"}],
                "isError": True,
            }

    if name == "get_weather":
        city = str(arguments.get("city", "")).strip()
        report = _MOCK_WEATHER.get(city.lower()) or _MOCK_WEATHER.get(city)
        if report is None:
            supported = ", ".join(sorted({"Beijing", "Shanghai", "Shenzhen", "Tokyo", "San Francisco"}))
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"Unknown city '{city}'. Supported demo cities: {supported}",
                    }
                ],
                "isError": True,
            }
        return {
            "content": [{"type": "text", "text": report}],
            "isError": False,
        }

    return {
        "content": [{"type": "text", "text": f"Unknown MCP tool: {name}"}],
        "isError": True,
    }


def _write_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no `id` and require no response
        if req_id is None:
            continue

        if method == "initialize":
            _write_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "small-agent-demo-mcp", "version": "0.1.0"},
                    },
                }
            )
        elif method == "ping":
            _write_json({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            _write_json({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            result = _handle_tool_call(
                name=str(params.get("name", "")),
                arguments=params.get("arguments") or {},
            )
            _write_json({"jsonrpc": "2.0", "id": req_id, "result": result})
        else:
            _write_json(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )


if __name__ == "__main__":
    main()

"""Tests for SSE streaming, incremental tool_calls assembly, and streaming Agent loop."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

from small_agent import (
    Agent,
    AgentHooks,
    Message,
    OpenAICompatClient,
    StreamEvent,
    ToolCallStreamAssembler,
    TraceHook,
)
from small_agent.tools.builtin import create_default_registry


class _FakeSSEHTTPResponse:
    """Simulates a urllib HTTPResponse yielding raw SSE lines."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = [line.encode("utf-8") for line in lines]

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self) -> _FakeSSEHTTPResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _sse_data(obj: dict[str, Any]) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n"


class TestStreamingAndToolAssembly(unittest.TestCase):
    def test_tool_call_stream_assembler_interleaved_and_malformed(self) -> None:
        assembler = ToolCallStreamAssembler()

        # Interleaved fragments for index 0 and index 1
        assembler.feed(
            {
                "index": 0,
                "id": "call_a",
                "function": {"name": "read_file", "arguments": '{"pa'},
            }
        )
        assembler.feed(
            {
                "index": 1,
                "id": "call_b",
                "function": {"name": "list_dir", "arguments": '{"path":'},
            }
        )
        assembler.feed({"index": 0, "function": {"arguments": 'th": "README.md"}'}})
        assembler.feed({"index": 1, "function": {"arguments": ' "."}'}})
        # Malformed truncated JSON for index 2 should capture parse_error, not crash
        assembler.feed(
            {
                "index": 2,
                "id": "call_c",
                "function": {"name": "write_file", "arguments": '{"path": "x.txt"'},
            }
        )

        calls = assembler.build()
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0].id, "call_a")
        self.assertEqual(calls[0].name, "read_file")
        self.assertEqual(calls[0].arguments, {"path": "README.md"})
        self.assertIsNone(calls[0].parse_error)

        self.assertEqual(calls[1].id, "call_b")
        self.assertEqual(calls[1].name, "list_dir")
        self.assertEqual(calls[1].arguments, {"path": "."})

        self.assertEqual(calls[2].id, "call_c")
        self.assertIsNotNone(calls[2].parse_error)

    def test_openai_compat_chat_stream_sse_parsing(self) -> None:
        sse_lines = [
            ": keep-alive\n",
            "\n",
            _sse_data(
                {
                    "choices": [
                        {"index": 0, "delta": {"reasoning_content": "先思考一下"}, "finish_reason": None}
                    ]
                }
            ),
            _sse_data(
                {
                    "choices": [
                        {"index": 0, "delta": {"content": "好的，"}, "finish_reason": None}
                    ]
                }
            ),
            _sse_data(
                {
                    "choices": [
                        {"index": 0, "delta": {"content": "我去读取文件。"}, "finish_reason": None}
                    ]
                }
            ),
            _sse_data(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_read_1",
                                        "type": "function",
                                        "function": {"name": "read_file", "arguments": ""},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            ),
            _sse_data(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '{"path": '}},
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            ),
            _sse_data(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '"README.md"}'}},
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ),
            # Trailing usage-only chunk with empty choices
            _sse_data(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 35,
                        "total_tokens": 155,
                    },
                }
            ),
            "data: [DONE]\n",
        ]

        captured: dict[str, Any] = {}

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeSSEHTTPResponse:
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeSSEHTTPResponse(sse_lines)

        client = OpenAICompatClient(
            api_key="sk-test",
            base_url="https://api.example.com/v1",
            model="deepseek-flash",
        )
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            events = list(
                client.chat_stream(
                    messages=[Message(role="user", content="Read README.md")],
                    tools=[{"type": "function", "function": {"name": "read_file"}}],
                )
            )

        self.assertTrue(captured["body"]["stream"])
        self.assertEqual(captured["body"]["stream_options"], {"include_usage": True})
        self.assertEqual(captured["headers"]["Accept"], "text/event-stream")

        types = [e.type for e in events]
        self.assertEqual(types[0], "reasoning_delta")
        self.assertEqual(types.count("text_delta"), 2)
        self.assertEqual(types.count("tool_call_delta"), 3)
        self.assertEqual(types[-1], "done")

        final = events[-1].response
        self.assertIsNotNone(final)
        assert final is not None
        self.assertEqual(final.content, "好的，我去读取文件。")
        self.assertEqual(final.finish_reason, "tool_calls")
        self.assertEqual(final.usage.total_tokens, 155)
        self.assertEqual(len(final.tool_calls), 1)
        self.assertEqual(final.tool_calls[0].id, "call_read_1")
        self.assertEqual(final.tool_calls[0].name, "read_file")
        self.assertEqual(final.tool_calls[0].arguments, {"path": "README.md"})

    def test_stream_options_400_automatic_retry(self) -> None:
        bodies: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeSSEHTTPResponse:
            body = json.loads(req.data.decode("utf-8"))
            bodies.append(body)
            if "stream_options" in body:
                raise urllib.error.HTTPError(
                    url=req.full_url,
                    code=400,
                    msg="Bad Request",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b'{"error": "Unsupported parameter: stream_options"}'),
                )
            return _FakeSSEHTTPResponse(
                [
                    _sse_data({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}),
                    "data: [DONE]\n",
                ]
            )

        client = OpenAICompatClient(api_key="sk-test", base_url="https://api.example.com/v1")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            events = list(client.chat_stream(messages=[Message(role="user", content="hi")]))

        self.assertEqual(len(bodies), 2)
        self.assertIn("stream_options", bodies[0])
        self.assertNotIn("stream_options", bodies[1])
        self.assertFalse(client.include_stream_usage)
        self.assertEqual(events[-1].response.content, "ok")  # type: ignore[union-attr]

    def test_agent_streaming_end_to_end_with_tool_and_trace_ttft(self) -> None:
        step1_sse = [
            _sse_data(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_w1",
                                        "type": "function",
                                        "function": {"name": "write_file", "arguments": '{"path": "out.txt", '},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                }
            ),
            _sse_data(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": '"content": "streamed ok"}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ),
            "data: [DONE]\n",
        ]
        step2_sse = [
            _sse_data({"choices": [{"delta": {"content": "已写入 "}, "finish_reason": None}]}),
            _sse_data({"choices": [{"delta": {"content": "out.txt。"}, "finish_reason": "stop"}]}),
            _sse_data({"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}}),
            "data: [DONE]\n",
        ]
        responses = [_FakeSSEHTTPResponse(step1_sse), _FakeSSEHTTPResponse(step2_sse)]

        seen_stream_events: list[StreamEvent] = []

        class CaptureStreamHook(AgentHooks):
            def on_llm_stream_event(self, event: StreamEvent) -> None:
                seen_stream_events.append(event)

        with tempfile.TemporaryDirectory() as tmpdir:
            trace = TraceHook()
            client = OpenAICompatClient(api_key="sk-test", base_url="https://api.example.com/v1")
            agent = Agent(
                llm=client,
                tools=create_default_registry(tmpdir),
                hooks=[trace, CaptureStreamHook()],
                stream=True,
            )

            with patch("urllib.request.urlopen", side_effect=lambda req, timeout=0: responses.pop(0)):
                result = agent.run("Write out.txt")

            self.assertEqual(result.content, "已写入 out.txt。")
            self.assertEqual(result.steps, 2)
            self.assertEqual(result.usage.total_tokens, 60)
            self.assertEqual((Path(tmpdir) / "out.txt").read_text(encoding="utf-8"), "streamed ok")
            self.assertEqual(trace.tool_names, ["write_file"])

            # Verify TraceHook recorded TTFT on streaming LLM responses
            llm_resp_events = [e for e in trace.events if e["event"] == "llm_response"]
            self.assertEqual(len(llm_resp_events), 2)
            self.assertIn("ttft_ms", llm_resp_events[0])
            self.assertIn("ttft_ms", llm_resp_events[1])
            self.assertTrue(any(e.type == "tool_call_delta" for e in seen_stream_events))
            self.assertTrue(any(e.type == "text_delta" for e in seen_stream_events))


if __name__ == "__main__":
    unittest.main()

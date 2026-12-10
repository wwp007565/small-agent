"""End-to-end tests verifying every layer of small-agent without external network access."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from small_agent import (
    Agent,
    AgentHooks,
    BaseLLMClient,
    LLMResponse,
    Message,
    OpenAICompatClient,
    SessionMemory,
    ToolCall,
    ToolResult,
    TraceHook,
    Usage,
)
from small_agent.tools.base import FunctionTool
from small_agent.tools.builtin import create_default_registry


class ScriptedLLMClient(BaseLLMClient):
    """Returns a scripted sequence of LLMResponses and records all sent messages."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools})
        if not self._responses:
            raise AssertionError("ScriptedLLMClient ran out of scripted responses")
        return self._responses.pop(0)


class RecordingHook(AgentHooks):
    def __init__(self, reject_tools: set[str] | None = None) -> None:
        self.events: list[str] = []
        self.reject_tools = reject_tools or set()

    def on_step_start(self, step: int) -> None:
        self.events.append(f"step:{step}")

    def before_tool_call(self, tool_call: ToolCall) -> bool:
        self.events.append(f"before_tool:{tool_call.name}")
        return tool_call.name not in self.reject_tools

    def after_tool_call(self, tool_call: ToolCall, result: ToolResult) -> None:
        self.events.append(f"after_tool:{tool_call.name}:err={result.is_error}")


class TestAgentEndToEnd(unittest.TestCase):
    def test_multi_step_write_and_read_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = create_default_registry(tmpdir)
            llm = ScriptedLLMClient(
                [
                    LLMResponse(
                        content="Creating note.txt",
                        tool_calls=[
                            ToolCall(
                                id="call_1",
                                name="write_file",
                                arguments={"path": "notes/hello.txt", "content": "hi agent\nline 2"},
                            )
                        ],
                        usage=Usage(10, 5, 15),
                    ),
                    LLMResponse(
                        content="Reading note back to verify",
                        tool_calls=[
                            ToolCall(
                                id="call_2",
                                name="read_file",
                                arguments={"path": "notes/hello.txt"},
                            )
                        ],
                        usage=Usage(20, 8, 28),
                    ),
                    LLMResponse(
                        content="Done! Wrote and verified notes/hello.txt.",
                        tool_calls=[],
                        usage=Usage(30, 10, 40),
                    ),
                ]
            )
            hook = RecordingHook()
            agent = Agent(llm=llm, tools=registry, hooks=[hook], max_steps=5)

            result = agent.run("Create notes/hello.txt and verify it")

            self.assertEqual(result.content, "Done! Wrote and verified notes/hello.txt.")
            self.assertEqual(result.steps, 3)
            self.assertFalse(result.stopped_by_max_steps)
            self.assertEqual(result.usage.total_tokens, 83)
            self.assertEqual(
                (Path(tmpdir) / "notes/hello.txt").read_text(encoding="utf-8"),
                "hi agent\nline 2",
            )
            self.assertIn("after_tool:read_file:err=False", hook.events)

    def test_error_self_correction_and_hook_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = create_default_registry(tmpdir)
            llm = ScriptedLLMClient(
                [
                    # Step 1: unknown tool + rejected tool in one turn
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="c1", name="non_existent_tool", arguments={}),
                            ToolCall(
                                id="c2",
                                name="run_shell",
                                arguments={"command": "echo forbidden"},
                            ),
                        ]
                    ),
                    # Step 2: model observes both errors and responds cleanly
                    LLMResponse(content="Recovered after tool error and policy rejection."),
                ]
            )
            hook = RecordingHook(reject_tools={"run_shell"})
            agent = Agent(llm=llm, tools=registry, hooks=[hook])

            result = agent.run("Test recovery")
            self.assertEqual(result.steps, 2)
            self.assertIn("Recovered", result.content)

            # Verify both error messages were fed back to the LLM on step 2
            step2_messages = llm.calls[1]["messages"]
            tool_msgs = [m for m in step2_messages if m.role == "tool"]
            self.assertEqual(len(tool_msgs), 2)
            self.assertIn("Unknown tool", tool_msgs[0].content)
            self.assertIn("rejected", tool_msgs[1].content)

    def test_max_steps_guardrail(self) -> None:
        registry = create_default_registry(".")
        registry.register(
            FunctionTool(
                name="ping",
                description="Return pong",
                parameters={"type": "object", "properties": {}},
                fn=lambda: "pong",
            )
        )
        llm = ScriptedLLMClient(
            [
                LLMResponse(tool_calls=[ToolCall(id="c1", name="ping")]),
                LLMResponse(tool_calls=[ToolCall(id="c2", name="ping")]),
            ]
        )
        agent = Agent(llm=llm, tools=registry, max_steps=2)
        result = agent.run("Loop forever")

        self.assertTrue(result.stopped_by_max_steps)
        self.assertEqual(result.steps, 2)

    def test_workspace_path_traversal_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            registry = create_default_registry(tmpdir)
            res = registry.execute(
                ToolCall(id="c_escape", name="read_file", arguments={"path": "../../etc/passwd"})
            )
            self.assertTrue(res.is_error)
            self.assertIn("outside workspace", res.output)

    def test_session_memory_sliding_window_and_persistence(self) -> None:
        memory = SessionMemory(system_prompt="SYS", max_messages=2)
        memory.add(Message(role="user", content="u1"))
        memory.add(
            Message(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="t1", name="list_dir", arguments={})],
            )
        )
        memory.add(Message(role="tool", content="file.txt", tool_call_id="t1", name="list_dir"))
        memory.add(Message(role="assistant", content="done"))

        # Last 2 messages would be [tool, assistant], so orphan `tool` must be dropped
        window = memory.get_messages()
        self.assertEqual([m.role for m in window], ["system", "assistant"])

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "session.json"
            memory.save(save_path)
            loaded = SessionMemory.load(save_path)
            self.assertEqual(len(loaded.get_messages()), 5)
            self.assertEqual(loaded.get_messages()[2].tool_calls[0].name, "list_dir")

    def test_openai_compat_client_protocol(self) -> None:
        captured: dict[str, Any] = {}

        class _FakeHTTPResponse:
            def __init__(self, body: dict[str, Any]) -> None:
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> _FakeHTTPResponse:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

        fake_api_response = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_xyz",
                                "type": "function",
                                "function": {
                                    "name": "list_dir",
                                    "arguments": '{"path": "."}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }

        def fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
            captured["url"] = req.full_url
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeHTTPResponse(fake_api_response)

        client = OpenAICompatClient(
            api_key="sk-test",
            base_url="https://api.example.com/v1/",
            model="test-model",
            temperature=0.1,
            timeout=30.0,
        )
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            resp = client.chat(
                messages=[Message(role="user", content="hello")],
                tools=[{"type": "function", "function": {"name": "list_dir"}}],
            )

        self.assertEqual(captured["url"], "https://api.example.com/v1/chat/completions")
        self.assertEqual(captured["headers"]["Authorization"], "Bearer sk-test")
        self.assertEqual(captured["body"]["model"], "test-model")
        self.assertEqual(captured["body"]["tool_choice"], "auto")
        self.assertTrue(resp.has_tool_calls)
        self.assertEqual(resp.tool_calls[0].name, "list_dir")
        self.assertEqual(resp.tool_calls[0].arguments, {"path": "."})
        self.assertEqual(resp.usage.total_tokens, 120)

    def test_trace_hook_records_events_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            trace_file = Path(tmpdir) / "traces" / "run.jsonl"
            trace = TraceHook(trace_path=trace_file, record_messages=True)
            registry = create_default_registry(tmpdir)
            llm = ScriptedLLMClient(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="c1", name="list_dir", arguments={"path": "."})
                        ],
                        usage=Usage(12, 6, 18),
                    ),
                    LLMResponse(content="Empty dir.", usage=Usage(24, 5, 29)),
                ]
            )
            agent = Agent(llm=llm, tools=registry, hooks=[trace])
            agent.run("List files")

            self.assertEqual(trace.tool_names, ["list_dir"])
            self.assertEqual(len(trace.tool_results), 1)
            self.assertFalse(trace.tool_results[0].is_error)
            self.assertTrue(trace_file.is_file())

            lines = [
                json.loads(line)
                for line in trace_file.read_text(encoding="utf-8").splitlines()
            ]
            event_types = [entry["event"] for entry in lines]
            self.assertEqual(
                event_types,
                [
                    "step_start",
                    "llm_request",
                    "llm_response",
                    "tool_call",
                    "tool_result",
                    "step_start",
                    "llm_request",
                    "llm_response",
                ],
            )
            self.assertIsNotNone(lines[2]["latency_ms"])
            self.assertIn("messages", lines[1])


if __name__ == "__main__":
    unittest.main()

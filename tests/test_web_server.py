"""Tests for the minimal Web UI SSE backend, WebApprovalHook, and HTML asset."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Iterator

from small_agent import (
    Agent,
    BaseLLMClient,
    CompactingMemory,
    LLMResponse,
    Message,
    PlanStore,
    StreamEvent,
    ToolCall,
    UpdatePlanTool,
    Usage,
)
from small_agent.tools.builtin import create_default_registry
from small_agent.web import WebSessionService, format_sse
from small_agent.web.server import STATIC_HTML_PATH


class _StreamingQueueLLM(BaseLLMClient):
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        return self._responses.pop(0)

    def chat_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[StreamEvent]:
        resp = self.chat(messages, tools)
        yield StreamEvent(type="reasoning_delta", text="thinking...")
        if resp.content:
            mid = max(1, len(resp.content) // 2)
            yield StreamEvent(type="text_delta", text=resp.content[:mid])
            yield StreamEvent(type="text_delta", text=resp.content[mid:])
        yield StreamEvent(type="done", response=resp)


class TestWebSessionService(unittest.TestCase):
    def test_stream_chat_emits_live_events_and_plan_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = create_default_registry(tmp)
            plan_store = PlanStore()
            tools.register(UpdatePlanTool(plan_store))

            llm = _StreamingQueueLLM(
                [
                    LLMResponse(
                        content="Planning first.",
                        tool_calls=[
                            ToolCall(
                                id="c1",
                                name="update_plan",
                                arguments={
                                    "goal": "Check files",
                                    "steps": [
                                        {"id": "1", "title": "List dir", "status": "done"}
                                    ],
                                },
                            )
                        ],
                        usage=Usage(40, 15, 55),
                    ),
                    LLMResponse(
                        content="All set!",
                        usage=Usage(80, 10, 90),
                    ),
                ]
            )
            agent = Agent(llm=llm, tools=tools, stream=True)
            service = WebSessionService(
                agent=agent,
                model_label="test-model",
                plan_store=plan_store,
            )

            initial = service.get_state()
            self.assertEqual(initial["model"], "test-model")
            self.assertIn("update_plan", initial["tools"])

            events = list(service.stream_chat("Make a plan"))
            names = [ev for ev, _ in events]

            self.assertIn("step_start", names)
            self.assertIn("reasoning_delta", names)
            self.assertIn("text_delta", names)
            self.assertIn("tool_call", names)
            self.assertIn("tool_result", names)
            self.assertIn("plan_update", names)
            self.assertEqual(names[-1], "done")

            done_payload = events[-1][1]
            self.assertEqual(done_payload["content"], "All set!")
            self.assertEqual(done_payload["usage"]["total_tokens"], 145)
            self.assertEqual(len(done_payload["state"]["plan"]["steps"]), 1)

            # Verify SSE framing helper
            frame = format_sse("text_delta", {"text": "hi"})
            self.assertTrue(frame.startswith("event: text_delta\ndata: "))
            self.assertTrue(frame.endswith("\n\n"))
            parsed = json.loads(frame.splitlines()[1][len("data: ") :])
            self.assertEqual(parsed, {"text": "hi"})

    def test_web_approval_flow_allows_and_rejects_sensitive_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tools = create_default_registry(tmp)
            llm = _StreamingQueueLLM(
                [
                    # Step 1: write_file (will be APPROVED)
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "ok.txt", "content": "approved!"},
                            )
                        ]
                    ),
                    # Step 2: run_shell (will be REJECTED)
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="s1",
                                name="run_shell",
                                arguments={"command": "echo should_not_run"},
                            )
                        ]
                    ),
                    # Step 3: final response acknowledging rejection
                    LLMResponse(content="Wrote ok.txt; shell command was rejected."),
                ]
            )
            agent = Agent(llm=llm, tools=tools, stream=True)
            service = WebSessionService(
                agent=agent,
                require_approval=True,
                approval_timeout=5.0,
            )

            seen: list[tuple[str, dict[str, Any]]] = []
            for ev_name, payload in service.stream_chat("Write file then run shell"):
                seen.append((ev_name, payload))
                if ev_name == "approval_request":
                    approve = payload["name"] == "write_file"
                    ok = service.resolve_approval(payload["approval_id"], approve)
                    self.assertTrue(ok)

            self.assertEqual((Path(tmp) / "ok.txt").read_text(encoding="utf-8"), "approved!")
            tool_results = [p for n, p in seen if n == "tool_result"]
            self.assertFalse(tool_results[0]["is_error"])
            self.assertTrue(tool_results[1]["is_error"])
            self.assertIn("rejected by the user", tool_results[1]["output"])

    def test_clear_and_compact_session(self) -> None:
        llm = _StreamingQueueLLM([LLMResponse(content="Compacted summary.")])
        mem = CompactingMemory(llm=llm, system_prompt="SYS", max_tokens=5000, keep_recent=2)
        for i in range(4):
            mem.add(Message(role="user", content=f"msg {i}"))

        plan_store = PlanStore()
        plan_store.update(steps=[{"id": "1", "title": "t1", "status": "pending"}])

        agent = Agent(llm=llm, memory=mem)
        service = WebSessionService(agent=agent, plan_store=plan_store)

        comp = service.compact_session()
        self.assertTrue(comp["compacted"])
        self.assertEqual(comp["summary"], "Compacted summary.")

        cleared = service.clear_session()
        self.assertEqual(cleared["message_count"], 1)  # system prompt only
        self.assertEqual(cleared["plan"]["steps"], [])

    def test_concurrent_chat_rejected_while_running(self) -> None:
        gate = threading.Event()
        entered = threading.Event()

        class _BlockingLLM(BaseLLMClient):
            def chat(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
                entered.set()
                gate.wait(timeout=5.0)
                return LLMResponse(content="done")

        agent = Agent(llm=_BlockingLLM(), stream=False)
        service = WebSessionService(agent=agent)

        stream1 = service.stream_chat("first")
        self.assertTrue(entered.wait(timeout=2.0))
        with self.assertRaises(RuntimeError):
            next(service.stream_chat("second"))

        gate.set()
        events = list(stream1)
        self.assertEqual(events[-1][0], "done")

    def test_static_html_asset_exists_and_wires_all_endpoints(self) -> None:
        self.assertTrue(STATIC_HTML_PATH.is_file())
        html = STATIC_HTML_PATH.read_text(encoding="utf-8")
        for endpoint in ("/api/state", "/api/chat", "/api/approve", "/api/clear", "/api/compact"):
            self.assertIn(endpoint, html)


if __name__ == "__main__":
    unittest.main()

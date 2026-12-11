"""Tests for LoopGuardHook (soft warn + hard abort + ping-pong) and Observation Offloading."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path
from typing import Any

from small_agent import (
    Agent,
    BaseLLMClient,
    LLMResponse,
    LoopGuardHook,
    Message,
    ToolCall,
    ToolRegistry,
)
from small_agent.tools.base import FunctionTool
from small_agent.tools.builtin import create_default_registry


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


class TestObservationOffloading(unittest.TestCase):
    def test_large_output_offloads_to_disk_preserves_tail_and_is_searchable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = create_default_registry(root, max_output_chars=1200, enable_offload=True)

            # Construct a 15,000-char output with a secret needle in the middle and traceback at the tail
            lines = ["START_HEADER_LINE"]
            for i in range(1, 300):
                if i == 150:
                    lines.append("MIDDLE_SECRET_NEEDLE=OFFLOAD_999")
                else:
                    lines.append(f"log line {i:04d} " + ("x" * 40))
            lines.append("FINAL_TRACEBACK: AssertionError: expected 42 got 41")
            huge_text = "\n".join(lines)

            registry.register(
                FunctionTool(
                    name="emit_logs",
                    description="Emit long logs",
                    parameters={"type": "object", "properties": {}},
                    fn=lambda: huge_text,
                    is_read_only=True,
                )
            )

            res = registry.execute(ToolCall(id="call_big_1", name="emit_logs", arguments={}))
            self.assertFalse(res.is_error)
            # Both head and tail traceback MUST be preserved!
            self.assertIn("START_HEADER_LINE", res.output)
            self.assertIn("FINAL_TRACEBACK: AssertionError: expected 42 got 41", res.output)
            self.assertIn(".small_agent/tool_outputs/", res.output)
            # Middle needle was omitted from inline preview
            self.assertNotIn("OFFLOAD_999", res.output)

            # Extract the offloaded relative path from the preview
            match = re.search(r"(\.small_agent/tool_outputs/[^\s\]]+\.txt)", res.output)
            self.assertIsNotNone(match)
            assert match is not None
            rel_path = match.group(1)
            self.assertTrue((root / rel_path).is_file())

            # Agent can inspect the middle needle via grep_search and read_file natively!
            grep_res = registry.execute(
                ToolCall(
                    id="call_grep",
                    name="grep_search",
                    arguments={"path": rel_path, "query": "MIDDLE_SECRET_NEEDLE"},
                )
            )
            self.assertFalse(grep_res.is_error)
            self.assertIn("OFFLOAD_999", grep_res.output)

            read_res = registry.execute(
                ToolCall(
                    id="call_read",
                    name="read_file",
                    arguments={"path": rel_path, "start_line": 150, "end_line": 152},
                )
            )
            self.assertFalse(read_res.is_error)
            self.assertIn("OFFLOAD_999", read_res.output)

    def test_offload_directory_prunes_oldest_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            offload_dir = Path(tmp) / "outputs"
            registry = ToolRegistry(
                max_output_chars=300,
                offload_dir=offload_dir,
                workspace_dir=tmp,
                preview_head_chars=100,
                preview_tail_chars=100,
                max_offload_files=3,
            )
            registry.register(
                FunctionTool(
                    name="big",
                    description="Big output",
                    parameters={"type": "object", "properties": {}},
                    fn=lambda: "A" * 1000,
                )
            )
            for i in range(5):
                registry.execute(ToolCall(id=f"c{i}", name="big", arguments={}))

            remaining = sorted(p.name for p in offload_dir.glob("*.txt"))
            self.assertEqual(len(remaining), 3)
            self.assertTrue(remaining[-1].startswith("0005_"))


class TestLoopGuardHook(unittest.TestCase):
    def test_consecutive_repeat_soft_warns_then_recovers(self) -> None:
        executions = {"count": 0}
        registry = ToolRegistry()

        def flaky(mode: str) -> str:
            executions["count"] += 1
            if mode == "bad":
                return "still failing"
            return "fixed!"

        registry.register(
            FunctionTool(
                name="try_fix",
                description="Try fix",
                parameters={"type": "object", "properties": {}},
                fn=flaky,
            )
        )

        # Calls 1 & 2 run `bad`; Call 3 is soft-rejected with corrective guidance;
        # Call 4 switches to `good` and succeeds!
        llm = _QueueLLM(
            [
                LLMResponse(tool_calls=[ToolCall(id="c1", name="try_fix", arguments={"mode": "bad"})]),
                LLMResponse(tool_calls=[ToolCall(id="c2", name="try_fix", arguments={"mode": "bad"})]),
                LLMResponse(tool_calls=[ToolCall(id="c3", name="try_fix", arguments={"mode": "bad"})]),
                LLMResponse(tool_calls=[ToolCall(id="c4", name="try_fix", arguments={"mode": "good"})]),
                LLMResponse(content="Switched approach and fixed it!"),
            ]
        )
        guard = LoopGuardHook(repeat_threshold=3, max_strikes=2)
        agent = Agent(llm=llm, tools=registry, hooks=[guard], max_steps=10)
        result = agent.run("Fix the bug")

        self.assertEqual(result.content, "Switched approach and fixed it!")
        self.assertIsNone(result.stopped_reason)
        # 3rd call was blocked before executing; only 1, 2, and 4 executed
        self.assertEqual(executions["count"], 3)
        self.assertEqual(len(guard.warnings), 1)
        # Verify the corrective guidance reached the LLM on step 4
        step4_tool_msgs = [m for m in llm.calls[3] if m.role == "tool"]
        self.assertIn("Loop detected", step4_tool_msgs[-1].content)

    def test_stubborn_loop_aborts_cleanly_and_keeps_memory_valid(self) -> None:
        registry = ToolRegistry()
        registry.register(
            FunctionTool(
                name="noop",
                description="Noop",
                parameters={"type": "object", "properties": {}},
                fn=lambda: "nothing",
            )
        )
        llm = _QueueLLM(
            [
                LLMResponse(tool_calls=[ToolCall(id="c1", name="noop", arguments={"x": 1})]),
                LLMResponse(tool_calls=[ToolCall(id="c2", name="noop", arguments={"x": 1})]),
                # Strike 1 (soft reject)
                LLMResponse(tool_calls=[ToolCall(id="c3", name="noop", arguments={"x": 1})]),
                # Strike 2 (hard abort)
                LLMResponse(tool_calls=[ToolCall(id="c4", name="noop", arguments={"x": 1})]),
                # Next user turn in the SAME session verifies memory stayed protocol-valid
                LLMResponse(content="Fresh turn works cleanly!"),
            ]
        )
        guard = LoopGuardHook(repeat_threshold=3, max_strikes=2)
        agent = Agent(llm=llm, tools=registry, hooks=[guard], max_steps=15)

        res1 = agent.run("Stuck task")
        self.assertEqual(res1.stopped_reason, "loop_detected")
        self.assertEqual(res1.steps, 4)
        self.assertFalse(res1.stopped_by_max_steps)
        self.assertIn("Stopped by LoopGuard", res1.content)

        # Ensure every assistant(tool_calls) in memory is properly paired with a tool message
        msgs = agent.memory.get_messages()
        for idx, msg in enumerate(msgs):
            if msg.role == "assistant" and msg.tool_calls:
                self.assertGreater(len(msgs), idx + 1)
                self.assertEqual(msgs[idx + 1].role, "tool")

        # Next user turn resets LoopGuard automatically and succeeds
        res2 = agent.run("New unrelated turn")
        self.assertEqual(res2.content, "Fresh turn works cleanly!")
        self.assertIsNone(res2.stopped_reason)

    def test_ping_pong_oscillation_detected(self) -> None:
        registry = ToolRegistry()
        registry.register(
            FunctionTool(
                name="tool_a",
                description="A",
                parameters={"type": "object", "properties": {}},
                fn=lambda: "a",
            )
        )
        registry.register(
            FunctionTool(
                name="tool_b",
                description="B",
                parameters={"type": "object", "properties": {}},
                fn=lambda: "b",
            )
        )

        # A -> B -> A -> B triggers ping-pong warning on 4th call!
        llm = _QueueLLM(
            [
                LLMResponse(tool_calls=[ToolCall(id="1", name="tool_a", arguments={"v": 1})]),
                LLMResponse(tool_calls=[ToolCall(id="2", name="tool_b", arguments={"v": 2})]),
                LLMResponse(tool_calls=[ToolCall(id="3", name="tool_a", arguments={"v": 1})]),
                LLMResponse(tool_calls=[ToolCall(id="4", name="tool_b", arguments={"v": 2})]),
                LLMResponse(content="Stopped oscillating."),
            ]
        )
        guard = LoopGuardHook(repeat_threshold=3, ping_pong_cycles=2, max_strikes=2)
        agent = Agent(llm=llm, tools=registry, hooks=[guard], max_steps=10)
        res = agent.run("Test ping pong")

        self.assertEqual(res.content, "Stopped oscillating.")
        self.assertEqual(len(guard.warnings), 1)
        self.assertIn("ping-pong", guard.warnings[0])


if __name__ == "__main__":
    unittest.main()

"""Tests for find_files, grep_search, edit_file, and parallel tool execution."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

from small_agent import (
    Agent,
    BaseLLMClient,
    DelegateTaskTool,
    EditFileTool,
    FindFilesTool,
    GrepSearchTool,
    LLMResponse,
    Message,
    ToolCall,
    ToolRegistry,
    create_default_subagent_specs,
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


class TestCodingTools(unittest.TestCase):
    def test_find_files_recursive_and_ignores_hidden_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "pkg").mkdir(parents=True)
            (root / "src" / "pkg" / "app.py").write_text("x = 1\n", encoding="utf-8")
            (root / "src" / "readme.md").write_text("# hi\n", encoding="utf-8")
            (root / "__pycache__").mkdir()
            (root / "__pycache__" / "app.cpython-39.pyc").write_bytes(b"\x00\x01")
            (root / ".git").mkdir()
            (root / ".git" / "ignored.py").write_text("# git\n", encoding="utf-8")

            tool = FindFilesTool(root)
            out = tool.execute(pattern="*.py")
            self.assertEqual(out, "src/pkg/app.py")

            with self.assertRaises(ValueError):
                tool.execute(pattern="*.py", path="../../")

    def test_grep_search_literal_regex_case_and_binary_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.py").write_text(
                "def calculate_tax(amount):\n    return amount * 0.1\n",
                encoding="utf-8",
            )
            (root / "b.md").write_text("CALCULATE_TAX notes\n", encoding="utf-8")
            (root / "bin.dat").write_bytes(b"calculate_tax\x00binary")

            tool = GrepSearchTool(root)

            # Literal case-sensitive + file_pattern filter
            py_only = tool.execute(query="calculate_tax", file_pattern="*.py")
            self.assertIn("a.py:1: def calculate_tax(amount):", py_only)
            self.assertNotIn("b.md", py_only)
            self.assertNotIn("bin.dat", py_only)

            # Case-insensitive across all text files (binary still skipped)
            ci = tool.execute(query="calculate_tax", case_sensitive=False)
            self.assertIn("a.py:1:", ci)
            self.assertIn("b.md:1:", ci)
            self.assertNotIn("bin.dat", ci)

            # Regex search
            rx = tool.execute(query=r"amount\s*\*\s*0\.\d+", is_regex=True)
            self.assertIn("a.py:2:", rx)

            # Invalid regex surfaces actionable error
            with self.assertRaises(ValueError):
                tool.execute(query="[unclosed", is_regex=True)

    def test_edit_file_unique_ambiguous_replace_all_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "config.py"
            target.write_text(
                "TIMEOUT = 10\nRETRY = 10\nMODE = 'dev'\n",
                encoding="utf-8",
            )
            tool = EditFileTool(root)

            # Unique surgical edit succeeds
            msg = tool.execute(path="config.py", old_text="MODE = 'dev'", new_text="MODE = 'prod'")
            self.assertIn("replaced 1 occurrence(s)", msg)
            self.assertIn("MODE = 'prod'", target.read_text(encoding="utf-8"))

            # Ambiguous match without replace_all fails with line numbers
            with self.assertRaises(ValueError) as ctx:
                tool.execute(path="config.py", old_text="10", new_text="30")
            self.assertIn("matched 2 times", str(ctx.exception))
            self.assertIn("lines: 1, 2", str(ctx.exception))

            # replace_all=True replaces every occurrence
            msg_all = tool.execute(
                path="config.py", old_text="10", new_text="30", replace_all=True
            )
            self.assertIn("replaced 2 occurrence(s)", msg_all)
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                "TIMEOUT = 30\nRETRY = 30\nMODE = 'prod'\n",
            )

            # Missing old_text gives clear error
            with self.assertRaises(ValueError):
                tool.execute(path="config.py", old_text="NON_EXISTENT", new_text="x")

            # Empty old_text rejected
            with self.assertRaises(ValueError):
                tool.execute(path="config.py", old_text="", new_text="x")


class TestParallelToolExecution(unittest.TestCase):
    def test_read_only_tools_run_concurrently_and_preserve_order(self) -> None:
        registry = ToolRegistry()

        def slow_lookup(label: str, delay: float) -> str:
            time.sleep(delay)
            return f"result:{label}"

        registry.register(
            FunctionTool(
                name="slow_read",
                description="Read-only slow lookup",
                parameters={"type": "object", "properties": {}},
                fn=slow_lookup,
                is_read_only=True,
            )
        )

        llm = _QueueLLM(
            [
                LLMResponse(
                    tool_calls=[
                        # First takes longest so completion order differs from call order
                        ToolCall(id="c1", name="slow_read", arguments={"label": "first", "delay": 0.16}),
                        ToolCall(id="c2", name="slow_read", arguments={"label": "second", "delay": 0.08}),
                        ToolCall(id="c3", name="slow_read", arguments={"label": "third", "delay": 0.12}),
                    ]
                ),
                LLMResponse(content="All three read."),
            ]
        )

        agent = Agent(llm=llm, tools=registry, parallel_tool_calls=True, max_tool_workers=3)
        t0 = time.perf_counter()
        result = agent.run("Run 3 reads")
        elapsed = time.perf_counter() - t0

        self.assertEqual(result.content, "All three read.")
        # Sequential would take >= 0.36s; parallel should finish in ~0.16-0.25s
        self.assertLess(elapsed, 0.32)

        # Tool messages fed back to LLM MUST remain in exact original order [c1, c2, c3]
        tool_msgs = [m for m in llm.calls[1] if m.role == "tool"]
        self.assertEqual([m.tool_call_id for m in tool_msgs], ["c1", "c2", "c3"])
        self.assertEqual(
            [m.content for m in tool_msgs],
            ["result:first", "result:second", "result:third"],
        )

    def test_mutating_tool_acts_as_causal_barrier_between_reads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "val.txt").write_text("VALUE=BEFORE\n", encoding="utf-8")

            registry = create_default_registry(root)
            llm = _QueueLLM(
                [
                    # Single turn: read -> edit -> read
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="r1", name="read_file", arguments={"path": "val.txt"}),
                            ToolCall(
                                id="e1",
                                name="edit_file",
                                arguments={
                                    "path": "val.txt",
                                    "old_text": "VALUE=BEFORE",
                                    "new_text": "VALUE=AFTER",
                                },
                            ),
                            ToolCall(id="r2", name="read_file", arguments={"path": "val.txt"}),
                        ]
                    ),
                    LLMResponse(content="Updated safely."),
                ]
            )
            agent = Agent(llm=llm, tools=registry, parallel_tool_calls=True)
            agent.run("Read, edit, read")

            tool_msgs = [m for m in llm.calls[1] if m.role == "tool"]
            self.assertIn("VALUE=BEFORE", tool_msgs[0].content)
            self.assertIn("Successfully edited", tool_msgs[1].content)
            self.assertIn("VALUE=AFTER", tool_msgs[2].content)

    def test_parallel_read_only_researcher_subagents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("A=1\n", encoding="utf-8")
            (root / "b.txt").write_text("B=2\n", encoding="utf-8")

            class SlowSubLLM(BaseLLMClient):
                def chat(self, messages: list[Message], tools: list[dict[str, Any]] | None = None) -> LLMResponse:
                    time.sleep(0.12)
                    return LLMResponse(content=f"done:{messages[-1].content}")

            registry = create_default_registry(root)
            specs = create_default_subagent_specs(researcher_llm=SlowSubLLM())
            delegate = DelegateTaskTool(
                default_llm=SlowSubLLM(),
                parent_tools=registry,
                specs=specs,
                max_depth=1,
            )
            registry.register(delegate)

            self.assertTrue(delegate.is_concurrency_safe({"role": "researcher"}))
            self.assertFalse(delegate.is_concurrency_safe({"role": "coder"}))

            main_llm = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="d1", name="delegate_task", arguments={"role": "researcher", "task": "t1"}),
                            ToolCall(id="d2", name="delegate_task", arguments={"role": "researcher", "task": "t2"}),
                        ]
                    ),
                    LLMResponse(content="Both researchers finished."),
                ]
            )
            agent = Agent(llm=main_llm, tools=registry, parallel_tool_calls=True)
            t0 = time.perf_counter()
            agent.run("Investigate in parallel")
            elapsed = time.perf_counter() - t0

            self.assertLess(elapsed, 0.22)
            self.assertEqual(len(delegate.runs), 2)


if __name__ == "__main__":
    unittest.main()

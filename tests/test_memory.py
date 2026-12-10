"""Unit and integration tests for CompactingMemory and LongTermMemoryStore."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from small_agent import (
    Agent,
    BaseLLMClient,
    CompactingMemory,
    LLMResponse,
    LongTermMemoryStore,
    Message,
    ToolCall,
    ToolRegistry,
    register_memory_tools,
)
from small_agent.memory.compacting import estimate_tokens


class _QueueLLM(BaseLLMClient):
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class TestCompactingMemory(unittest.TestCase):
    def test_estimate_tokens_handles_ascii_and_cjk(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertGreater(estimate_tokens("hello world"), 0)
        self.assertGreater(estimate_tokens("你好世界，测试中文估算"), 5)

    def test_auto_compacts_preserving_tool_pair_boundaries(self) -> None:
        llm = _QueueLLM(
            [
                LLMResponse(content="User created app.py and listed directory."),
            ]
        )
        events: list[tuple[int, int, str]] = []
        mem = CompactingMemory(
            llm=llm,
            system_prompt="SYS",
            max_tokens=200,
            keep_recent=3,  # Would land directly on the `tool` message at index 2
            on_compact=lambda b, a, s: events.append((b, a, s)),
        )

        # Populate enough text to exceed max_tokens=200, with a tool call pair right at the cut
        mem.add(Message(role="user", content="A" * 500))
        mem.add(
            Message(
                role="assistant",
                content="Calling list_dir",
                tool_calls=[ToolCall(id="tc1", name="list_dir", arguments={"path": "."})],
            )
        )
        mem.add(Message(role="tool", content="B" * 500, tool_call_id="tc1", name="list_dir"))
        mem.add(Message(role="assistant", content="Done listing."))
        mem.add(Message(role="user", content="Next question"))

        msgs = mem.get_messages()

        self.assertEqual(mem.compaction_count, 1)
        self.assertEqual(len(events), 1)
        self.assertEqual(msgs[0].role, "system")
        self.assertEqual(msgs[0].content, "SYS")
        self.assertEqual(msgs[1].role, "system")
        self.assertIn("User created app.py", msgs[1].content)
        # Kept tail must never start with an orphan tool message
        self.assertNotEqual(msgs[2].role, "tool")
        self.assertEqual(msgs[-1].content, "Next question")

    def test_save_and_load_preserves_summary(self) -> None:
        llm = _QueueLLM([LLMResponse(content="Summary v1")])
        mem = CompactingMemory(llm=llm, system_prompt="SYS", max_tokens=5000, keep_recent=2)
        for i in range(4):
            mem.add(Message(role="user", content=f"msg {i}"))
        self.assertTrue(mem.compact_now(force=True))

        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "compacted.json"
            mem.save(save_path)
            loaded = CompactingMemory.load_with_llm(save_path, llm=llm)
            self.assertEqual(loaded.summary, "Summary v1")
            msgs = loaded.get_messages()
            self.assertIn("Summary v1", msgs[1].content)

    def test_compaction_failure_does_not_crash(self) -> None:
        llm = _QueueLLM([RuntimeError("temporary network failure")])
        mem = CompactingMemory(llm=llm, system_prompt="SYS", max_tokens=200, keep_recent=2)
        for i in range(5):
            mem.add(Message(role="user", content="X" * 200))

        msgs = mem.get_messages()
        self.assertEqual(mem.compaction_count, 0)
        # Still returns original messages cleanly without raising
        self.assertEqual(len(msgs), 6)  # 1 system + 5 user


class TestLongTermMemory(unittest.TestCase):
    def test_store_upsert_search_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = LongTermMemoryStore(Path(tmp) / "ltm.json")
            store.upsert("code_style", "偏好简洁的 Python 类型注解", tags=["python", "style"])
            store.upsert("editor", "日常使用 VS Code", tags=["tools"])

            hits = store.search("Python 注解")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0].topic, "code_style")

            all_entries = store.search("")
            self.assertEqual(len(all_entries), 2)

            self.assertTrue(store.delete("editor"))
            self.assertFalse(store.delete("editor"))
            self.assertEqual(len(store.list_all()), 1)

    def test_cross_session_remember_and_recall_via_agent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "memory.json"

            # Session 1: Agent saves preference via `remember` tool
            store1 = LongTermMemoryStore(store_path)
            reg1 = ToolRegistry()
            register_memory_tools(reg1, store1)
            llm1 = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="c1",
                                name="remember",
                                arguments={
                                    "topic": "reply_style",
                                    "content": "回复一律先给结论再给代码示例",
                                    "tags": ["preference"],
                                },
                            )
                        ]
                    ),
                    LLMResponse(content="已记住你的回复偏好。"),
                ]
            )
            agent1 = Agent(llm=llm1, tools=reg1)
            res1 = agent1.run("请记住：以后回复一律先给结论再给代码示例")
            self.assertIn("已记住", res1.content)

            # Session 2: Brand-new Agent with empty short-term memory recalls from disk
            store2 = LongTermMemoryStore(store_path)
            reg2 = ToolRegistry()
            register_memory_tools(reg2, store2)
            hint = store2.format_topics_hint()
            self.assertIn("reply_style", hint)

            llm2 = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="c2",
                                name="recall",
                                arguments={"query": "reply_style"},
                            )
                        ]
                    ),
                    LLMResponse(content="你的偏好是：回复一律先给结论再给代码示例。"),
                ]
            )
            agent2 = Agent(llm=llm2, tools=reg2, system_prompt=f"SYS\n{hint}")
            res2 = agent2.run("我之前让你记住的回复偏好是什么？")
            self.assertIn("先给结论", res2.content)

            # Confirm the recall tool actually returned the persisted memory to llm2
            tool_msg = next(m for m in llm2.calls[1] if m.role == "tool")
            self.assertIn("回复一律先给结论再给代码示例", tool_msg.content)


if __name__ == "__main__":
    unittest.main()

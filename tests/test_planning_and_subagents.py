"""Tests for Task Planning (`update_plan`) and Multi-Agent delegation (`delegate_task`)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from small_agent import (
    Agent,
    BaseLLMClient,
    CompactingMemory,
    DelegateTaskTool,
    LLMResponse,
    Message,
    PlanStore,
    SessionMemory,
    SubAgentSpec,
    ToolCall,
    UpdatePlanTool,
    Usage,
    create_default_subagent_specs,
)
from small_agent.config import AgentConfig
from small_agent.tools.builtin import create_default_registry


class _QueueLLM(BaseLLMClient):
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
            raise AssertionError("QueueLLM ran out of scripted responses")
        return self._responses.pop(0)


class TestTaskPlanning(unittest.TestCase):
    def test_plan_store_validation_and_dynamic_context_injection(self) -> None:
        store = PlanStore()
        tool = UpdatePlanTool(store)

        out = tool.execute(
            goal="Ship v0.3",
            steps=[
                {"id": "1", "title": "Inspect code", "status": "done"},
                {"id": "2", "title": "Write tests", "status": "in_progress", "note": "unit + e2e"},
            ],
        )
        self.assertIn("Plan (1/2 done)", out)
        self.assertIn("[x] 1. Inspect code (done)", out)
        self.assertIn("[~] 2. Write tests (in_progress) — unit + e2e", out)

        with self.assertRaises(ValueError):
            tool.execute(steps=[{"title": "Bad", "status": "invalid_status"}])

        mem = SessionMemory(
            system_prompt="BASE_SYS",
            dynamic_context_provider=store.format_context_hint,
        )
        msgs = mem.get_messages()
        self.assertEqual(len(msgs), 1)
        self.assertIn("BASE_SYS", msgs[0].content)
        self.assertIn("Ship v0.3", msgs[0].content)

        # Updating the plan dynamically updates subsequent `get_messages()` calls
        tool.execute(
            steps=[
                {"id": "1", "title": "Inspect code", "status": "done"},
                {"id": "2", "title": "Write tests", "status": "done"},
            ]
        )
        updated_sys = mem.get_messages()[0].content
        self.assertIn("Plan (2/2 done)", updated_sys)

    def test_plan_persists_in_system_prompt_after_compaction(self) -> None:
        store = PlanStore()
        store.update(
            goal="Refactor memory",
            steps=[{"id": "1", "title": "Verify compaction", "status": "in_progress"}],
        )
        llm = _QueueLLM([LLMResponse(content="Compacted summary.")])
        mem = CompactingMemory(
            llm=llm,
            system_prompt="BASE_SYS",
            max_tokens=5000,
            keep_recent=2,
            dynamic_context_provider=store.format_context_hint,
        )
        for i in range(4):
            mem.add(Message(role="user", content=f"turn {i}"))
        self.assertTrue(mem.compact_now(force=True))

        msgs = mem.get_messages()
        self.assertIn("Verify compaction", msgs[0].content)
        self.assertIn("Compacted summary.", msgs[1].content)


class TestSubAgentDelegation(unittest.TestCase):
    def test_orchestrator_plans_and_delegates_to_isolated_researcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            (workspace / "service.py").write_text(
                "PORT = 8080\nSECRET_TAG = 'ORCH-99'\n",
                encoding="utf-8",
            )

            tools = create_default_registry(workspace)
            plan_store = PlanStore()
            tools.register(UpdatePlanTool(plan_store))

            # Dedicated LLM for the read-only researcher sub-agent
            sub_llm = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="sub_1", name="list_dir", arguments={"path": "."}),
                            ToolCall(
                                id="sub_2",
                                name="read_file",
                                arguments={"path": "service.py"},
                            ),
                        ],
                        usage=Usage(60, 20, 80),
                    ),
                    LLMResponse(
                        content="Found service.py: PORT=8080, SECRET_TAG='ORCH-99'.",
                        usage=Usage(120, 18, 138),
                    ),
                ]
            )

            # Orchestrator LLM plans -> delegates -> updates plan -> answers user
            main_llm = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="m_1",
                                name="update_plan",
                                arguments={
                                    "goal": "Find PORT and SECRET_TAG",
                                    "steps": [
                                        {
                                            "id": "1",
                                            "title": "Delegate workspace inspection",
                                            "status": "in_progress",
                                        },
                                        {
                                            "id": "2",
                                            "title": "Summarize findings",
                                            "status": "pending",
                                        },
                                    ],
                                },
                            )
                        ],
                        usage=Usage(100, 30, 130),
                    ),
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="m_2",
                                name="delegate_task",
                                arguments={
                                    "role": "researcher",
                                    "task": "Inspect workspace files and report PORT and SECRET_TAG.",
                                },
                            )
                        ],
                        usage=Usage(140, 25, 165),
                    ),
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="m_3",
                                name="update_plan",
                                arguments={
                                    "steps": [
                                        {
                                            "id": "1",
                                            "title": "Delegate workspace inspection",
                                            "status": "done",
                                        },
                                        {
                                            "id": "2",
                                            "title": "Summarize findings",
                                            "status": "done",
                                        },
                                    ]
                                },
                            )
                        ],
                        usage=Usage(190, 25, 215),
                    ),
                    LLMResponse(
                        content="service.py configures PORT=8080 and SECRET_TAG=ORCH-99.",
                        usage=Usage(220, 18, 238),
                    ),
                ]
            )

            specs = create_default_subagent_specs(researcher_llm=sub_llm)
            delegate_tool = DelegateTaskTool(
                default_llm=main_llm,
                parent_tools=tools,
                specs=specs,
                max_depth=1,
            )
            tools.register(delegate_tool)

            memory = SessionMemory(
                system_prompt="ORCHESTRATOR_SYS",
                dynamic_context_provider=plan_store.format_context_hint,
            )
            agent = Agent(llm=main_llm, tools=tools, memory=memory, max_steps=8)

            result = agent.run("Find PORT and SECRET_TAG in this project.")

            self.assertEqual(result.steps, 4)
            self.assertIn("ORCH-99", result.content)
            self.assertEqual(len(delegate_tool.runs), 1)
            self.assertEqual(delegate_tool.runs[0].role, "researcher")
            self.assertEqual(delegate_tool.runs[0].tool_names, ["list_dir", "read_file"])
            self.assertEqual(delegate_tool.total_usage.total_tokens, 218)

            # Permission isolation: researcher must NOT receive write_file, edit_file, run_shell, update_plan, or delegate_task
            sub_tool_names = {
                t["function"]["name"] for t in (sub_llm.calls[0]["tools"] or [])
            }
            self.assertEqual(
                sub_tool_names,
                {"list_dir", "find_files", "grep_search", "read_file"},
            )

            # Context isolation: main agent's step 2 saw the live Plan in its system prompt,
            # and never received raw `read_file` tool messages in its history
            self.assertIn("Plan (0/2 done)", main_llm.calls[1]["messages"][0].content)
            main_tool_names = [
                m.name for m in main_llm.calls[-1]["messages"] if m.role == "tool"
            ]
            self.assertNotIn("read_file", main_tool_names)
            self.assertIn("delegate_task", main_tool_names)

    def test_recursion_depth_guard_blocks_nested_delegation(self) -> None:
        tools = create_default_registry(".")
        dummy_llm = _QueueLLM([])
        delegate = DelegateTaskTool(
            default_llm=dummy_llm,
            parent_tools=tools,
            max_depth=1,
            current_depth=1,
        )
        with self.assertRaises(RuntimeError) as ctx:
            delegate.execute(role="researcher", task="Should fail")
        self.assertIn("max_depth", str(ctx.exception))

    def test_nested_delegation_increments_depth_and_rolls_up_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            workspace = Path(tmpdir)
            (workspace / "info.txt").write_text("NESTED_OK=777\n", encoding="utf-8")

            tools = create_default_registry(workspace)

            # Depth 2 (leaf researcher) reads info.txt
            researcher_llm = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(id="r1", name="read_file", arguments={"path": "info.txt"})
                        ],
                        usage=Usage(30, 10, 40),
                    ),
                    LLMResponse(content="NESTED_OK is 777.", usage=Usage(50, 10, 60)),
                ]
            )
            # Depth 1 (coder) delegates to depth 2 researcher
            coder_llm = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="c1",
                                name="delegate_task",
                                arguments={"role": "researcher", "task": "Read info.txt"},
                            )
                        ],
                        usage=Usage(80, 20, 100),
                    ),
                    LLMResponse(
                        content="Coder confirmed NESTED_OK=777 via researcher.",
                        usage=Usage(110, 15, 125),
                    ),
                ]
            )
            # Depth 0 (main orchestrator) delegates to depth 1 coder
            main_llm = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="m1",
                                name="delegate_task",
                                arguments={"role": "coder", "task": "Check NESTED_OK"},
                            )
                        ],
                        usage=Usage(90, 18, 108),
                    ),
                    LLMResponse(content="Final: NESTED_OK=777.", usage=Usage(120, 12, 132)),
                ]
            )

            specs = create_default_subagent_specs(
                researcher_llm=researcher_llm,
                coder_llm=coder_llm,
                max_steps=15,
            )
            delegate = DelegateTaskTool(
                default_llm=main_llm,
                parent_tools=tools,
                specs=specs,
                max_depth=2,
            )
            tools.register(delegate)

            agent = Agent(llm=main_llm, tools=tools)
            result = agent.run("Find NESTED_OK")

            self.assertIn("777", result.content)
            # Coder (depth 1 < max_depth 2) MUST see `delegate_task`
            coder_tools = {t["function"]["name"] for t in (coder_llm.calls[0]["tools"] or [])}
            self.assertIn("delegate_task", coder_tools)
            # Researcher (depth 2 == max_depth 2) MUST NOT see `delegate_task`
            researcher_tools = {
                t["function"]["name"] for t in (researcher_llm.calls[0]["tools"] or [])
            }
            self.assertNotIn("delegate_task", researcher_tools)

            # Both nested runs rolled up into top-level `delegate.runs` with exact depths & tokens
            self.assertEqual(len(delegate.runs), 2)
            self.assertEqual([(r.role, r.depth) for r in delegate.runs], [("researcher", 2), ("coder", 1)])
            self.assertEqual(delegate.total_usage.total_tokens, 40 + 60 + 100 + 125)

    def test_allow_delegation_false_blocks_role_from_nesting(self) -> None:
        tools = create_default_registry(".")
        leaf_llm = _QueueLLM([LLMResponse(content="done")])
        specs = [
            SubAgentSpec(
                role="strict_leaf",
                description="Leaf only",
                system_prompt="Leaf",
                allowed_tools=["list_dir"],
                llm=leaf_llm,
                allow_delegation=False,
            )
        ]
        delegate = DelegateTaskTool(
            default_llm=leaf_llm,
            parent_tools=tools,
            specs=specs,
            max_depth=3,
        )
        delegate.execute(role="strict_leaf", task="Inspect")
        seen_tools = {t["function"]["name"] for t in (leaf_llm.calls[0]["tools"] or [])}
        self.assertEqual(seen_tools, {"list_dir"})

    def test_config_reads_subagent_env_settings(self) -> None:
        env = {
            "OPENAI_API_KEY": "sk-x",
            "SUBAGENT_MODEL": "deepseek-flash",
            "SUBAGENT_MAX_DEPTH": "3",
            "SUBAGENT_MAX_STEPS": "25",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = AgentConfig.from_env("/nonexistent/.env")
        self.assertEqual(cfg.subagent_model, "deepseek-flash")
        self.assertEqual(cfg.subagent_max_depth, 3)
        self.assertEqual(cfg.subagent_max_steps, 25)


if __name__ == "__main__":
    unittest.main()

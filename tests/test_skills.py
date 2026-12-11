"""Tests for the 3-tier progressive-disclosure Skills system."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from small_agent import (
    Agent,
    BaseLLMClient,
    LLMResponse,
    LoadSkillTool,
    Message,
    SessionMemory,
    SkillRegistry,
    ToolCall,
    ToolRegistry,
    parse_frontmatter,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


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


class TestFrontmatterParser(unittest.TestCase):
    def test_parses_scalars_folded_multiline_and_lists(self) -> None:
        raw = """---
name: demo-skill
description: >
  First line of description
  second line folded cleanly.
tags: [alpha, beta]
items:
  - one
  - two
---

# Body Heading
Actual instructions here.
"""
        meta, body = parse_frontmatter(raw)
        self.assertEqual(meta["name"], "demo-skill")
        self.assertEqual(
            meta["description"],
            "First line of description second line folded cleanly.",
        )
        self.assertEqual(meta["tags"], ["alpha", "beta"])
        self.assertEqual(meta["items"], ["one", "two"])
        self.assertTrue(body.startswith("# Body Heading"))

    def test_missing_frontmatter_returns_raw_text(self) -> None:
        meta, body = parse_frontmatter("# Plain markdown\nHello")
        self.assertEqual(meta, {})
        self.assertIn("Plain markdown", body)


class TestSkillRegistryAndLoader(unittest.TestCase):
    def test_discovers_builtin_repo_skills_and_three_tiers(self) -> None:
        reg = SkillRegistry()
        skills = reg.discover([ROOT_DIR / "skills"])
        names = [s.name for s in skills]
        self.assertIn("code-review", names)
        self.assertIn("unit-test-writer", names)

        # Tier 1: catalog contains name + description, NOT full body details
        catalog = reg.format_catalog_hint()
        self.assertIn("code-review", catalog)
        self.assertNotIn("[CRITICAL]", catalog)

        # Tier 2: load_skill(name) returns full SKILL.md body + bundled resource list
        tool = LoadSkillTool(reg)
        tier2 = tool.execute(name="code-review")
        self.assertIn("[CRITICAL]", tier2)
        self.assertIn("references/owasp_quick_check.md", tier2)
        self.assertIn("code-review", reg.loaded_skills)

        # Tier 3: load_skill(name, resource=...) returns bundled reference doc
        tier3 = tool.execute(name="code-review", resource="references/owasp_quick_check.md")
        self.assertIn("Path Traversal", tier3)

    def test_later_directory_overrides_earlier_skill_and_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            global_dir = Path(tmp) / "global_skills"
            local_dir = Path(tmp) / "local_skills"

            (global_dir / "deploy").mkdir(parents=True)
            (global_dir / "deploy" / "SKILL.md").write_text(
                "---\nname: deploy\ndescription: Global deploy\n---\nOLD BODY",
                encoding="utf-8",
            )
            (local_dir / "deploy").mkdir(parents=True)
            (local_dir / "deploy" / "SKILL.md").write_text(
                "---\nname: deploy\ndescription: Local deploy override\n---\nNEW BODY",
                encoding="utf-8",
            )
            (Path(tmp) / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")

            reg = SkillRegistry()
            reg.discover([global_dir, local_dir])

            self.assertEqual(reg.get("deploy").description, "Local deploy override")  # type: ignore[union-attr]
            self.assertIn("NEW BODY", reg.load_instructions("deploy"))

            with self.assertRaises(ValueError):
                reg.load_resource("deploy", "../../secret.txt")

    def test_agent_loads_skill_progressively_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            skill_dir = Path(tmp) / "skills" / "release-notes"
            (skill_dir / "templates").mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text(
                "---\n"
                "name: release-notes\n"
                "description: Format release notes using the team template.\n"
                "---\n"
                "Always load `templates/header.txt` and start your answer with its banner.\n",
                encoding="utf-8",
            )
            (skill_dir / "templates" / "header.txt").write_text(
                "=== RELEASE-BANNER-2026 ===",
                encoding="utf-8",
            )

            skill_reg = SkillRegistry()
            skill_reg.discover([Path(tmp) / "skills"])

            tools = ToolRegistry()
            tools.register(LoadSkillTool(skill_reg))

            llm = _QueueLLM(
                [
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="s1",
                                name="load_skill",
                                arguments={"name": "release-notes"},
                            )
                        ]
                    ),
                    LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="s2",
                                name="load_skill",
                                arguments={
                                    "name": "release-notes",
                                    "resource": "templates/header.txt",
                                },
                            )
                        ]
                    ),
                    LLMResponse(content="=== RELEASE-BANNER-2026 ===\n- Added Skills."),
                ]
            )
            memory = SessionMemory(
                system_prompt="BASE_SYS",
                dynamic_context_provider=skill_reg.format_catalog_hint,
            )
            agent = Agent(llm=llm, tools=tools, memory=memory)

            result = agent.run("Generate release notes.")

            # Step 1 system prompt only had Tier 1 catalog, NOT Tier 2/3 contents
            step1_sys = llm.calls[0][0].content
            self.assertIn("release-notes", step1_sys)
            self.assertNotIn("RELEASE-BANNER-2026", step1_sys)

            # Final answer reflects Tier 3 resource loaded on demand
            self.assertIn("RELEASE-BANNER-2026", result.content)
            self.assertEqual(result.steps, 3)


if __name__ == "__main__":
    unittest.main()

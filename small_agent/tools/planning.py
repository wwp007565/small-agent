"""Explicit Task Planning tool (`update_plan`) and live plan state store.

Allows an Agent to break complex tasks into steps, dynamically re-plan as new
information arrives, and keep the latest progress visible in context via
`PlanStore.format_context_hint()`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from small_agent.tools.base import BaseTool

PlanStatus = Literal["pending", "in_progress", "done", "blocked"]
VALID_STATUSES = ("pending", "in_progress", "done", "blocked")

_STATUS_ICONS = {
    "pending": "[ ]",
    "in_progress": "[~]",
    "done": "[x]",
    "blocked": "[!]",
}


@dataclass
class PlanStep:
    id: str
    title: str
    status: PlanStatus = "pending"
    note: str = ""


class PlanStore:
    """In-memory task board shared between `UpdatePlanTool`, Memory context, and CLI."""

    def __init__(self) -> None:
        self.goal: str = ""
        self.steps: list[PlanStep] = []

    def update(
        self,
        steps: list[dict[str, Any]],
        goal: str | None = None,
    ) -> str:
        if not isinstance(steps, list):
            raise ValueError("`steps` must be a list of step objects.")

        parsed: list[PlanStep] = []
        for idx, item in enumerate(steps, start=1):
            if not isinstance(item, dict):
                raise ValueError(f"Step #{idx} must be an object, got {type(item).__name__}.")
            title = str(item.get("title", "")).strip()
            if not title:
                raise ValueError(f"Step #{idx} is missing a non-empty 'title'.")
            status = str(item.get("status", "pending")).strip().lower()
            if status not in VALID_STATUSES:
                raise ValueError(
                    f"Invalid status '{status}' on step '{title}'. "
                    f"Allowed values: {', '.join(VALID_STATUSES)}"
                )
            step_id = str(item.get("id", idx)).strip() or str(idx)
            note = str(item.get("note", "") or "").strip()
            parsed.append(
                PlanStep(
                    id=step_id,
                    title=title,
                    status=status,  # type: ignore[arg-type]
                    note=note,
                )
            )

        if goal is not None:
            self.goal = str(goal).strip()
        self.steps = parsed
        return self.format_markdown()

    def clear(self) -> None:
        self.goal = ""
        self.steps.clear()

    @property
    def is_empty(self) -> bool:
        return len(self.steps) == 0

    def format_markdown(self) -> str:
        if not self.steps:
            return "(no active plan)"
        done_cnt = sum(1 for s in self.steps if s.status == "done")
        lines: list[str] = []
        header = f"Plan ({done_cnt}/{len(self.steps)} done)"
        if self.goal:
            header += f" — Goal: {self.goal}"
        lines.append(header)
        for step in self.steps:
            icon = _STATUS_ICONS.get(step.status, "[ ]")
            line = f"  {icon} {step.id}. {step.title} ({step.status})"
            if step.note:
                line += f" — {step.note}"
            lines.append(line)
        return "\n".join(lines)

    def format_context_hint(self) -> str:
        """Compact active-plan snippet for dynamic system prompt injection."""
        if not self.steps:
            return ""
        return (
            "[Current Task Plan — keep updated via `update_plan` as you make progress]\n"
            f"{self.format_markdown()}"
        )


class UpdatePlanTool(BaseTool):
    name = "update_plan"
    description = (
        "Create or update the explicit step-by-step task plan for multi-step work. "
        "Pass the complete list of steps with status ('pending', 'in_progress', 'done', 'blocked'). "
        "Keep at most one step 'in_progress' at a time, and update the plan whenever you finish a step "
        "or need to re-plan. Skip calling this tool for trivial one-step questions."
    )
    parameters = {
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "Optional short summary of the overall task goal.",
            },
            "steps": {
                "type": "array",
                "description": "Ordered list of plan steps.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "Short step identifier (e.g. '1', '2').",
                        },
                        "title": {
                            "type": "string",
                            "description": "Actionable description of the step.",
                        },
                        "status": {
                            "type": "string",
                            "enum": list(VALID_STATUSES),
                            "description": "Current status of the step.",
                        },
                        "note": {
                            "type": "string",
                            "description": "Optional brief note or blocker reason.",
                        },
                    },
                    "required": ["title", "status"],
                },
            },
        },
        "required": ["steps"],
    }

    def __init__(self, store: PlanStore) -> None:
        self.store = store

    def execute(
        self, steps: list[dict[str, Any]], goal: str | None = None
    ) -> str:
        return self.store.update(steps=steps, goal=goal)

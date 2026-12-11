"""Progressive-disclosure Skills loader (`SKILL.md`) with zero external dependencies.

Implements 3-tier progressive disclosure:
  - Tier 1 (Catalog): Only `name` + `description` from YAML frontmatter are injected
    into the System Prompt (~30-50 tokens per skill).
  - Tier 2 (Instructions): Full `SKILL.md` body is loaded on demand via `load_skill(name)`.
  - Tier 3 (Resources): Bundled reference/template/script files inside the skill folder
    are loaded on demand via `load_skill(name, resource="references/...")`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from small_agent.tools.base import BaseTool


def _strip_quotes(value: str) -> str:
    v = value.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
        return v[1:-1]
    return v


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Parse lightweight YAML frontmatter (`--- ... ---`) without PyYAML.

    Supports:
      - `key: value` scalars (plain or single/double quoted)
      - `key: [a, b, c]` inline lists
      - `key:` followed by `- item` list lines
      - `key: |` or `key: >` multiline block scalars
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")

    meta: dict[str, Any] = {}
    i = 0
    while i < len(fm_lines):
        raw = fm_lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if ":" not in raw or raw.startswith((" ", "\t")):
            i += 1
            continue

        key, _, rest = raw.partition(":")
        key = key.strip()
        val = rest.strip()

        # Multiline block scalar (`|` preserves newlines, `>` folds to spaces)
        if val in ("|", ">", "|-", ">-"):
            fold = val.startswith(">")
            block_lines: list[str] = []
            i += 1
            while i < len(fm_lines):
                nxt = fm_lines[i]
                if nxt.strip() == "":
                    block_lines.append("")
                    i += 1
                elif nxt.startswith((" ", "\t")):
                    block_lines.append(nxt.strip())
                    i += 1
                else:
                    break
            joined = " ".join(part for part in block_lines if part) if fold else "\n".join(block_lines)
            meta[key] = joined.strip()
            continue

        # Empty value -> check for subsequent `- item` list
        if val == "":
            items: list[str] = []
            i += 1
            while i < len(fm_lines):
                nxt = fm_lines[i].strip()
                if nxt.startswith("- "):
                    items.append(_strip_quotes(nxt[2:]))
                    i += 1
                elif nxt == "":
                    i += 1
                else:
                    break
            meta[key] = items if items else ""
            continue

        # Inline list `[a, b]`
        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            meta[key] = (
                [_strip_quotes(part) for part in inner.split(",") if part.strip()]
                if inner
                else []
            )
            i += 1
            continue

        meta[key] = _strip_quotes(val)
        i += 1

    return meta, body


@dataclass
class SkillMeta:
    """Metadata for a discovered skill (Tier 1 catalog entry)."""

    name: str
    description: str
    skill_file: Path
    root_dir: Path
    tags: list[str] = field(default_factory=list)
    resources: list[str] = field(default_factory=list)


class SkillRegistry:
    """Discovers `SKILL.md` folders and serves Tier 1 / Tier 2 / Tier 3 content."""

    def __init__(self) -> None:
        self._skills: dict[str, SkillMeta] = {}
        self.loaded_skills: list[str] = []

    def discover(self, directories: list[str | Path]) -> list[SkillMeta]:
        """Scan skill root directories for `*/SKILL.md`.

        Later directories take precedence over earlier ones when names collide
        (e.g. project-local skills override global user skills).
        """
        for raw_dir in directories:
            root = Path(raw_dir).resolve()
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir(), key=lambda p: p.name):
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                skill_file = entry / "SKILL.md"
                if not skill_file.is_file():
                    continue
                meta = self._parse_skill_dir(entry, skill_file)
                self._skills[meta.name] = meta
        return self.list_skills()

    @staticmethod
    def _parse_skill_dir(skill_dir: Path, skill_file: Path) -> SkillMeta:
        text = skill_file.read_text(encoding="utf-8", errors="replace")
        fm, body = parse_frontmatter(text)
        name = str(fm.get("name") or skill_dir.name).strip()
        description = str(fm.get("description") or "").strip()
        if not description:
            # Fallback to first non-empty non-heading line of body
            for line in body.splitlines():
                clean = line.strip().lstrip("#").strip()
                if clean:
                    description = clean[:160]
                    break
        raw_tags = fm.get("tags")
        tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []

        resources: list[str] = []
        for path in sorted(skill_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(skill_dir)
            if rel.name == "SKILL.md" and len(rel.parts) == 1:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            resources.append(rel.as_posix())

        return SkillMeta(
            name=name,
            description=description or f"Skill '{name}'",
            skill_file=skill_file,
            root_dir=skill_dir,
            tags=tags,
            resources=resources,
        )

    def list_skills(self) -> list[SkillMeta]:
        return [self._skills[k] for k in sorted(self._skills)]

    def list_names(self) -> list[str]:
        return sorted(self._skills)

    def get(self, name: str) -> SkillMeta | None:
        return self._skills.get(name)

    def format_catalog_hint(self) -> str:
        """Tier 1: compact catalog for System Prompt injection."""
        skills = self.list_skills()
        if not skills:
            return ""
        lines = [
            "[Available Skills — call `load_skill` BEFORE proceeding whenever a task matches a skill below]"
        ]
        for skill in skills:
            lines.append(f"- {skill.name}: {skill.description}")
        return "\n".join(lines)

    def load_instructions(self, name: str) -> str:
        """Tier 2: load full SKILL.md body + list any Tier 3 bundled resources."""
        skill = self._skills.get(name)
        if skill is None:
            available = ", ".join(self.list_names()) or "(none)"
            raise KeyError(f"Unknown skill '{name}'. Available skills: {available}")

        text = skill.skill_file.read_text(encoding="utf-8", errors="replace")
        _, body = parse_frontmatter(text)
        if name not in self.loaded_skills:
            self.loaded_skills.append(name)

        parts = [f"# Skill: {skill.name}\n", body.strip()]
        if skill.resources:
            res_lines = "\n".join(f"  - {r}" for r in skill.resources)
            parts.append(
                "\n\n## Bundled Resources (load on demand via "
                f"`load_skill(name='{skill.name}', resource='<path>')`)\n{res_lines}"
            )
        return "\n".join(parts).strip()

    def load_resource(self, name: str, resource: str) -> str:
        """Tier 3: safely read a bundled resource inside the skill directory."""
        skill = self._skills.get(name)
        if skill is None:
            available = ", ".join(self.list_names()) or "(none)"
            raise KeyError(f"Unknown skill '{name}'. Available skills: {available}")

        root = skill.root_dir.resolve()
        target = (root / resource).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Resource path '{resource}' escapes skill directory '{skill.name}'."
            ) from exc

        if not target.is_file():
            available_res = ", ".join(skill.resources) or "(none)"
            raise FileNotFoundError(
                f"Resource '{resource}' not found in skill '{skill.name}'. "
                f"Available resources: {available_res}"
            )
        if name not in self.loaded_skills:
            self.loaded_skills.append(name)
        content = target.read_text(encoding="utf-8", errors="replace")
        return f"# Skill Resource: {skill.name}/{resource}\n\n{content}"


class LoadSkillTool(BaseTool):
    """On-demand skill loader exposing Tier 2 instructions & Tier 3 resources."""

    name = "load_skill"
    is_read_only = True

    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry
        self.description = (
            "Load the full instructions of a specialized skill by `name` (Tier 2), "
            "or read one of its bundled reference/template files by also passing `resource` (Tier 3)."
        )
        names = registry.list_names()
        name_prop: dict[str, Any] = {
            "type": "string",
            "description": "Exact skill name from the Available Skills catalog.",
        }
        if names:
            name_prop["enum"] = names
        self.parameters = {
            "type": "object",
            "properties": {
                "name": name_prop,
                "resource": {
                    "type": "string",
                    "description": (
                        "Optional relative resource path listed under Bundled Resources "
                        "(e.g. 'references/checklist.md'). Omit to load SKILL.md."
                    ),
                },
            },
            "required": ["name"],
        }

    def execute(self, name: str, resource: str = "") -> str:
        clean_res = resource.strip()
        if clean_res:
            return self.registry.load_resource(name=name.strip(), resource=clean_res)
        return self.registry.load_instructions(name=name.strip())

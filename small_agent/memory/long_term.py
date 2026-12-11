"""Cross-session Long-Term Memory store and Agent memory tools.

Stores durable user preferences, project facts, and decisions in a local JSON file,
and exposes `remember`, `recall`, and `forget` as standard BaseTool plugins.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from small_agent.tools.base import BaseTool, ToolRegistry


@dataclass
class MemoryEntry:
    topic: str
    content: str
    tags: list[str]
    updated_at: str


class LongTermMemoryStore:
    """File-backed key-value + keyword-searchable long-term memory."""

    def __init__(self, store_path: str | Path = ".small_agent/memory.json") -> None:
        self.store_path = Path(store_path)

    def _read_all(self) -> dict[str, MemoryEntry]:
        if not self.store_path.is_file():
            return {}
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        entries: dict[str, MemoryEntry] = {}
        for item in raw.get("entries", []):
            entry = MemoryEntry(
                topic=str(item["topic"]),
                content=str(item["content"]),
                tags=[str(t) for t in item.get("tags", [])],
                updated_at=str(item.get("updated_at", "")),
            )
            entries[entry.topic] = entry
        return entries

    def _write_all(self, entries: dict[str, MemoryEntry]) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "entries": [asdict(entry) for entry in entries.values()],
        }
        self.store_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def upsert(
        self, topic: str, content: str, tags: list[str] | None = None
    ) -> MemoryEntry:
        clean_topic = topic.strip()
        if not clean_topic:
            raise ValueError("topic must not be empty")
        entries = self._read_all()
        entry = MemoryEntry(
            topic=clean_topic,
            content=content.strip(),
            tags=[t.strip() for t in (tags or []) if t.strip()],
            updated_at=datetime.now(timezone.utc).isoformat(),
        )
        entries[clean_topic] = entry
        self._write_all(entries)
        return entry

    def delete(self, topic: str) -> bool:
        entries = self._read_all()
        if topic in entries:
            del entries[topic]
            self._write_all(entries)
            return True
        return False

    def list_all(self) -> list[MemoryEntry]:
        entries = list(self._read_all().values())
        entries.sort(key=lambda e: e.updated_at, reverse=True)
        return entries

    def search(self, query: str = "", limit: int = 5) -> list[MemoryEntry]:
        entries = self.list_all()
        clean_query = query.strip().lower()
        if not clean_query:
            return entries[: max(1, limit)]

        # Tokenize both ASCII words and contiguous CJK segments / characters
        tokens = [
            tok
            for tok in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", clean_query)
            if tok
        ]

        scored: list[tuple[int, MemoryEntry]] = []
        for entry in entries:
            haystack = " ".join([entry.topic, entry.content, " ".join(entry.tags)]).lower()
            score = 0
            if clean_query in haystack:
                score += 10
            for tok in tokens:
                if tok in haystack:
                    score += 4
                elif len(tok) >= 3 and all("\u4e00" <= ch <= "\u9fff" for ch in tok):
                    # Bigram fallback for longer CJK compound phrases
                    bigrams = {tok[i : i + 2] for i in range(len(tok) - 1)}
                    score += 2 * sum(1 for bg in bigrams if bg in haystack)
            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda pair: (pair[0], pair[1].updated_at), reverse=True)
        return [entry for _, entry in scored[: max(1, limit)]]

    def format_topics_hint(self, max_topics: int = 20) -> str:
        """Compact list of saved memory topics suitable for system prompt injection."""
        entries = self.list_all()[:max_topics]
        if not entries:
            return ""
        topics = ", ".join(e.topic for e in entries)
        return (
            "You have long-term memory tools (`remember`, `recall`, `forget`). "
            f"Currently stored memory topics: [{topics}]. "
            "Use `recall` whenever the user refers to past preferences or prior sessions."
        )


class RememberTool(BaseTool):
    name = "remember"
    description = (
        "Save or update a durable fact, user preference, or decision in long-term "
        "memory so it persists across future sessions."
    )
    parameters = {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "Short unique key/topic (e.g. 'preferred_language', 'project_stack').",
            },
            "content": {
                "type": "string",
                "description": "The fact or preference to remember.",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional keywords/tags to aid future recall.",
            },
        },
        "required": ["topic", "content"],
    }

    def __init__(self, store: LongTermMemoryStore) -> None:
        self.store = store

    def execute(
        self, topic: str, content: str, tags: list[str] | None = None
    ) -> str:
        entry = self.store.upsert(topic=topic, content=content, tags=tags)
        return f"Remembered [{entry.topic}]: {entry.content}"


class RecallTool(BaseTool):
    name = "recall"
    is_read_only = True
    description = (
        "Search long-term memories saved from current or previous sessions. "
        "Pass an empty query to list the most recent memories."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Keyword or phrase to search (optional; empty lists recent memories).",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of entries to return (default: 5).",
            },
        },
        "required": [],
    }

    def __init__(self, store: LongTermMemoryStore) -> None:
        self.store = store

    def execute(self, query: str = "", limit: int = 5) -> str:
        matches = self.store.search(query=query, limit=int(limit))
        if not matches:
            return "(no matching long-term memories found)"
        lines = []
        for entry in matches:
            tag_str = f" tags={entry.tags}" if entry.tags else ""
            lines.append(f"- [{entry.topic}]{tag_str}: {entry.content}")
        return "\n".join(lines)


class ForgetTool(BaseTool):
    name = "forget"
    description = "Delete an outdated long-term memory entry by its exact topic."
    parameters = {
        "type": "object",
        "properties": {
            "topic": {
                "type": "string",
                "description": "Exact topic name to delete.",
            }
        },
        "required": ["topic"],
    }

    def __init__(self, store: LongTermMemoryStore) -> None:
        self.store = store

    def execute(self, topic: str) -> str:
        deleted = self.store.delete(topic)
        if deleted:
            return f"Deleted memory topic '{topic}'."
        return f"Memory topic '{topic}' not found."


def register_memory_tools(
    registry: ToolRegistry, store: LongTermMemoryStore
) -> None:
    """Register `remember`, `recall`, and `forget` into a ToolRegistry."""
    registry.register(RememberTool(store))
    registry.register(RecallTool(store))
    registry.register(ForgetTool(store))

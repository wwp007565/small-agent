"""File Checkpoints & Undo system for safe Coding Agent edits.

Snapshots target files immediately before `write_file` or `edit_file` mutates them,
allowing instant rollback via CLI (`/undo`, `/checkpoints`) or Web UI (`POST /api/undo`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from small_agent.core.hooks import AgentHooks
from small_agent.schema import ToolCall

_MAX_SNAPSHOT_BYTES = 5 * 1024 * 1024  # 5 MB safety cap


@dataclass
class FileSnapshot:
    rel_path: str
    existed: bool
    content_bytes: bytes | None


@dataclass
class Checkpoint:
    id: int
    tool_name: str
    rel_path: str
    timestamp: str
    snapshot: FileSnapshot


class CheckpointManager:
    """In-memory workspace file checkpoint stack supporting rollback & undo."""

    def __init__(
        self,
        workspace_dir: str | Path = ".",
        max_checkpoints: int = 50,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.max_checkpoints = max(1, max_checkpoints)
        self._checkpoints: list[Checkpoint] = []
        self._next_id = 1

    def _resolve_in_workspace(self, raw_path: str) -> tuple[Path, str]:
        candidate = (self.workspace_dir / raw_path).resolve()
        try:
            rel = candidate.relative_to(self.workspace_dir).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"Checkpoint path '{raw_path}' resolves outside workspace."
            ) from exc
        return candidate, rel

    def record_before_write(self, raw_path: str, tool_name: str) -> Checkpoint | None:
        """Capture the pre-edit state of `raw_path` before a file mutation occurs."""
        try:
            target, rel = self._resolve_in_workspace(raw_path)
        except ValueError:
            return None

        existed = target.is_file()
        content_bytes: bytes | None = None
        if existed:
            try:
                if target.stat().st_size > _MAX_SNAPSHOT_BYTES:
                    return None
                content_bytes = target.read_bytes()
            except OSError:
                return None

        cp = Checkpoint(
            id=self._next_id,
            tool_name=tool_name,
            rel_path=rel,
            timestamp=datetime.now(timezone.utc).isoformat(),
            snapshot=FileSnapshot(
                rel_path=rel,
                existed=existed,
                content_bytes=content_bytes,
            ),
        )
        self._next_id += 1
        self._checkpoints.append(cp)
        if len(self._checkpoints) > self.max_checkpoints:
            self._checkpoints = self._checkpoints[-self.max_checkpoints :]
        return cp

    def list_checkpoints(self) -> list[dict[str, Any]]:
        return [
            {
                "id": cp.id,
                "tool_name": cp.tool_name,
                "path": cp.rel_path,
                "existed": cp.snapshot.existed,
                "timestamp": cp.timestamp,
            }
            for cp in self._checkpoints
        ]

    @property
    def count(self) -> int:
        return len(self._checkpoints)

    def _restore_single(self, cp: Checkpoint) -> str:
        target, rel = self._resolve_in_workspace(cp.snapshot.rel_path)
        if cp.snapshot.existed:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(cp.snapshot.content_bytes or b"")
            return f"restored '{rel}'"
        if target.is_file():
            target.unlink()
            return f"deleted newly created '{rel}'"
        return f"'{rel}' already absent"

    def undo_last(self) -> dict[str, Any]:
        """Roll back the most recent file edit checkpoint."""
        if not self._checkpoints:
            raise IndexError("No checkpoints available to undo.")
        cp = self._checkpoints.pop()
        action = self._restore_single(cp)
        return {
            "undone_ids": [cp.id],
            "actions": [action],
            "remaining": len(self._checkpoints),
        }

    def restore_to(self, checkpoint_id: int) -> dict[str, Any]:
        """Roll back every checkpoint from the latest down through `checkpoint_id` (inclusive)."""
        target_idx: int | None = None
        for idx, cp in enumerate(self._checkpoints):
            if cp.id == checkpoint_id:
                target_idx = idx
                break
        if target_idx is None:
            raise KeyError(f"Checkpoint #{checkpoint_id} not found.")

        to_revert = list(reversed(self._checkpoints[target_idx:]))
        del self._checkpoints[target_idx:]
        actions = [self._restore_single(cp) for cp in to_revert]
        return {
            "undone_ids": [cp.id for cp in to_revert],
            "actions": actions,
            "remaining": len(self._checkpoints),
        }

    def clear(self) -> None:
        self._checkpoints.clear()


class CheckpointHook(AgentHooks):
    """Automatically snapshots files right before approved `write_file` / `edit_file` calls.

    Mount this hook AFTER ApprovalHook / LoopGuardHook so rejected calls never
    create unnecessary snapshots.
    """

    def __init__(self, manager: CheckpointManager) -> None:
        self.manager = manager

    def before_tool_call(self, tool_call: ToolCall) -> bool:
        if tool_call.name in ("write_file", "edit_file"):
            raw_path = tool_call.arguments.get("path")
            if raw_path:
                self.manager.record_before_write(str(raw_path), tool_name=tool_call.name)
        return True

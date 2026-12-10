"""Built-in workspace tools: list_dir, read_file, write_file, run_shell."""

from __future__ import annotations

import subprocess
from pathlib import Path

from small_agent.tools.base import BaseTool, ToolRegistry


def _resolve_in_workspace(workspace_dir: Path, raw_path: str) -> Path:
    """Resolve a user/LLM-provided path and ensure it stays inside workspace_dir."""
    root = workspace_dir.resolve()
    candidate = (root / raw_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Path '{raw_path}' resolves outside workspace '{root}'"
        ) from exc
    return candidate


class ListDirTool(BaseTool):
    name = "list_dir"
    description = "List files and subdirectories inside the workspace directory."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative directory path inside the workspace (default: '.').",
            }
        },
        "required": [],
    }

    def __init__(self, workspace_dir: str | Path = ".") -> None:
        self.workspace_dir = Path(workspace_dir).resolve()

    def execute(self, path: str = ".") -> str:
        target = _resolve_in_workspace(self.workspace_dir, path)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        lines = []
        for entry in entries:
            if entry.name.startswith(".") and entry.name not in (".env.example",):
                continue
            suffix = "/" if entry.is_dir() else f" ({entry.stat().st_size} bytes)"
            lines.append(f"{entry.name}{suffix}")
        return "\n".join(lines) if lines else "(empty directory)"


class ReadFileTool(BaseTool):
    name = "read_file"
    description = (
        "Read a UTF-8 text file inside the workspace with line numbers. "
        "Supports optional start_line and end_line (1-based, inclusive)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file inside the workspace.",
            },
            "start_line": {
                "type": "integer",
                "description": "1-based start line (default: 1).",
            },
            "end_line": {
                "type": "integer",
                "description": "1-based end line inclusive (default: 200).",
            },
        },
        "required": ["path"],
    }

    def __init__(self, workspace_dir: str | Path = ".") -> None:
        self.workspace_dir = Path(workspace_dir).resolve()

    def execute(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        target = _resolve_in_workspace(self.workspace_dir, path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not target.is_file():
            raise IsADirectoryError(f"Path is a directory, not a file: {path}")

        start = max(1, int(start_line))
        end = max(start, int(end_line))

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        selected = lines[start - 1 : end]
        numbered = [f"{idx}: {line}" for idx, line in enumerate(selected, start=start)]
        header = f"# {path} (showing lines {start}-{min(end, total)} of {total})"
        return header + "\n" + "\n".join(numbered)


class WriteFileTool(BaseTool):
    name = "write_file"
    description = (
        "Create or overwrite a UTF-8 text file inside the workspace. "
        "Automatically creates parent directories if needed."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the file inside the workspace.",
            },
            "content": {
                "type": "string",
                "description": "Full text content to write to the file.",
            },
        },
        "required": ["path", "content"],
    }

    def __init__(self, workspace_dir: str | Path = ".") -> None:
        self.workspace_dir = Path(workspace_dir).resolve()

    def execute(self, path: str, content: str) -> str:
        target = _resolve_in_workspace(self.workspace_dir, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} characters to {path}."


class RunShellTool(BaseTool):
    name = "run_shell"
    description = (
        "Execute a shell command in the workspace directory and return stdout/stderr "
        "and exit code. Use for running tests, scripts, git status, etc."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Shell command to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default: 15, max: 60).",
            },
        },
        "required": ["command"],
    }

    def __init__(self, workspace_dir: str | Path = ".") -> None:
        self.workspace_dir = Path(workspace_dir).resolve()

    def execute(self, command: str, timeout: int = 15) -> str:
        clamped_timeout = max(1, min(int(timeout), 60))
        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=str(self.workspace_dir),
                capture_output=True,
                text=True,
                timeout=clamped_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"Command timed out after {clamped_timeout}s: {command}"
            ) from exc

        parts = [f"exit_code: {proc.returncode}"]
        if proc.stdout.strip():
            parts.append(f"stdout:\n{proc.stdout.rstrip()}")
        if proc.stderr.strip():
            parts.append(f"stderr:\n{proc.stderr.rstrip()}")
        return "\n".join(parts)


def create_default_registry(
    workspace_dir: str | Path = ".", max_output_chars: int = 8000
) -> ToolRegistry:
    """Create a ToolRegistry pre-populated with the 4 built-in workspace tools."""
    registry = ToolRegistry(max_output_chars=max_output_chars)
    registry.register(ListDirTool(workspace_dir))
    registry.register(ReadFileTool(workspace_dir))
    registry.register(WriteFileTool(workspace_dir))
    registry.register(RunShellTool(workspace_dir))
    return registry

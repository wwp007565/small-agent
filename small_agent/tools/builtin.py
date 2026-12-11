"""Built-in workspace tools for a mini Coding Agent.

Read-only tools (safe for concurrent execution):
  - list_dir
  - find_files
  - grep_search
  - read_file

Mutating / side-effect tools (executed sequentially as causal barriers):
  - write_file
  - edit_file
  - run_shell
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from pathlib import Path

from small_agent.tools.base import BaseTool, ToolRegistry

_IGNORED_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".small_agent",
    "traces",
    ".mypy_cache",
    ".pytest_cache",
}
_MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024  # 2 MB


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


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            chunk = fh.read(1024)
        return b"\x00" in chunk
    except OSError:
        return True


class ListDirTool(BaseTool):
    name = "list_dir"
    is_read_only = True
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


class FindFilesTool(BaseTool):
    name = "find_files"
    is_read_only = True
    description = (
        "Recursively find files matching a glob pattern inside the workspace "
        "(e.g. '*.py', 'test_*.py', '*mcp*'). Skips .git, __pycache__, node_modules, etc."
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern matched against filename or relative path (e.g. '*.py').",
            },
            "path": {
                "type": "string",
                "description": "Relative directory to search under (default: '.').",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of file paths to return (default: 100, max: 500).",
            },
        },
        "required": ["pattern"],
    }

    def __init__(self, workspace_dir: str | Path = ".") -> None:
        self.workspace_dir = Path(workspace_dir).resolve()

    def execute(
        self, pattern: str, path: str = ".", max_results: int = 100
    ) -> str:
        target = _resolve_in_workspace(self.workspace_dir, path)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        limit = max(1, min(int(max_results), 500))
        matches: list[str] = []
        truncated = False

        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _IGNORED_DIRS and not d.startswith(".")
            )
            for fname in sorted(filenames):
                if fname.startswith(".") and fname not in (".env.example", ".gitignore"):
                    continue
                full_path = Path(dirpath) / fname
                rel_posix = full_path.relative_to(self.workspace_dir).as_posix()
                if fnmatch.fnmatch(fname, pattern) or fnmatch.fnmatch(rel_posix, pattern):
                    if len(matches) >= limit:
                        truncated = True
                        break
                    matches.append(rel_posix)
            if truncated:
                break

        if not matches:
            return f"(no files matching '{pattern}' under '{path}')"
        output = "\n".join(matches)
        if truncated:
            output += f"\n... (showing first {limit} matches; narrow `path` or `pattern`)"
        return output


class GrepSearchTool(BaseTool):
    name = "grep_search"
    is_read_only = True
    description = (
        "Search text or regex across files in the workspace and return matching "
        "`path:line: content` entries. Prefer this over reading many files blindly."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Literal text or regular expression to search for.",
            },
            "path": {
                "type": "string",
                "description": "Relative file or directory to search under (default: '.').",
            },
            "file_pattern": {
                "type": "string",
                "description": "Optional filename glob filter (e.g. '*.py', '*.md').",
            },
            "is_regex": {
                "type": "boolean",
                "description": "Interpret `query` as a Python regex (default: false).",
            },
            "case_sensitive": {
                "type": "boolean",
                "description": "Case-sensitive search (default: true).",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of matching lines to return (default: 50, max: 200).",
            },
        },
        "required": ["query"],
    }

    def __init__(self, workspace_dir: str | Path = ".") -> None:
        self.workspace_dir = Path(workspace_dir).resolve()

    def execute(
        self,
        query: str,
        path: str = ".",
        file_pattern: str = "",
        is_regex: bool = False,
        case_sensitive: bool = True,
        max_results: int = 50,
    ) -> str:
        if not query:
            raise ValueError("`query` must not be empty.")

        target = _resolve_in_workspace(self.workspace_dir, path)
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        flags = 0 if case_sensitive else re.IGNORECASE
        if is_regex:
            try:
                pattern = re.compile(query, flags)
            except re.error as exc:
                raise ValueError(f"Invalid regular expression '{query}': {exc}") from exc
        else:
            pattern = re.compile(re.escape(query), flags)

        limit = max(1, min(int(max_results), 200))
        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in _IGNORED_DIRS and not d.startswith(".")
                )
                for fname in sorted(filenames):
                    if fname.startswith(".") and fname not in (".env.example", ".gitignore"):
                        continue
                    if file_pattern and not fnmatch.fnmatch(fname, file_pattern):
                        continue
                    files_to_scan.append(Path(dirpath) / fname)

        hits: list[str] = []
        truncated = False
        for file_path in files_to_scan:
            try:
                if file_path.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                    continue
            except OSError:
                continue
            if _is_binary_file(file_path):
                continue

            rel_posix = file_path.relative_to(self.workspace_dir).as_posix()
            try:
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            for lineno, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    snippet = line.strip()
                    if len(snippet) > 240:
                        snippet = snippet[:240] + "..."
                    hits.append(f"{rel_posix}:{lineno}: {snippet}")
                    if len(hits) >= limit:
                        truncated = True
                        break
            if truncated:
                break

        if not hits:
            return f"(no matches for {query!r} under '{path}')"
        output = "\n".join(hits)
        if truncated:
            output += f"\n... (reached max_results={limit}; narrow `path`, `file_pattern`, or `query`)"
        return output


class ReadFileTool(BaseTool):
    name = "read_file"
    is_read_only = True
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
    is_read_only = False
    description = (
        "Create a new UTF-8 text file or overwrite an entire file inside the workspace. "
        "For surgical changes to an existing file, prefer `edit_file`."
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


class EditFileTool(BaseTool):
    name = "edit_file"
    is_read_only = False
    description = (
        "Perform a surgical search-and-replace edit on an existing file inside the workspace. "
        "By default (`replace_all=false`), `old_text` must appear exactly once so edits stay unambiguous."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Relative path to the existing file inside the workspace.",
            },
            "old_text": {
                "type": "string",
                "description": "Exact contiguous text to find (including indentation and newlines).",
            },
            "new_text": {
                "type": "string",
                "description": "Replacement text (may be empty string to delete `old_text`).",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence instead of requiring a unique match (default: false).",
            },
        },
        "required": ["path", "old_text", "new_text"],
    }

    def __init__(self, workspace_dir: str | Path = ".") -> None:
        self.workspace_dir = Path(workspace_dir).resolve()

    def execute(
        self,
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> str:
        if old_text == "":
            raise ValueError(
                "`old_text` must not be empty; use `write_file` to create or overwrite a file."
            )

        target = _resolve_in_workspace(self.workspace_dir, path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not target.is_file():
            raise IsADirectoryError(f"Path is a directory, not a file: {path}")

        content = target.read_text(encoding="utf-8")
        count = content.count(old_text)
        if count == 0:
            raise ValueError(
                f"`old_text` was not found in '{path}'. "
                "Re-read the file with `read_file` and match exact whitespace/indentation."
            )
        if count > 1 and not replace_all:
            # Find matching 1-based line numbers to help the model disambiguate
            match_lines: list[int] = []
            start_pos = 0
            while True:
                idx = content.find(old_text, start_pos)
                if idx == -1:
                    break
                match_lines.append(content.count("\n", 0, idx) + 1)
                start_pos = idx + len(old_text)
            lines_str = ", ".join(str(n) for n in match_lines[:10])
            raise ValueError(
                f"`old_text` matched {count} times in '{path}' (lines: {lines_str}). "
                "Include more surrounding context to make the match unique, or set `replace_all=true`."
            )

        first_idx = content.find(old_text)
        start_line = content.count("\n", 0, first_idx) + 1
        updated = content.replace(old_text, new_text) if replace_all else content.replace(old_text, new_text, 1)
        replaced_count = count if replace_all else 1

        old_lines = len(old_text.splitlines()) or 1
        new_lines = len(new_text.splitlines()) if new_text else 0
        delta = (new_lines - old_lines) * replaced_count
        sign = "+" if delta >= 0 else ""

        target.write_text(updated, encoding="utf-8")
        return (
            f"Successfully edited '{path}': replaced {replaced_count} occurrence(s) "
            f"starting at line {start_line} ({sign}{delta} lines)."
        )


class RunShellTool(BaseTool):
    name = "run_shell"
    is_read_only = False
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
    workspace_dir: str | Path = ".",
    max_output_chars: int = 8000,
    enable_offload: bool = True,
) -> ToolRegistry:
    """Create a ToolRegistry pre-populated with the 7 built-in Coding Agent tools."""
    ws = Path(workspace_dir).resolve()
    offload_dir = (ws / ".small_agent" / "tool_outputs") if enable_offload else None
    registry = ToolRegistry(
        max_output_chars=max_output_chars,
        offload_dir=offload_dir,
        workspace_dir=ws,
    )
    registry.register(ListDirTool(workspace_dir))
    registry.register(FindFilesTool(workspace_dir))
    registry.register(GrepSearchTool(workspace_dir))
    registry.register(ReadFileTool(workspace_dir))
    registry.register(WriteFileTool(workspace_dir))
    registry.register(EditFileTool(workspace_dir))
    registry.register(RunShellTool(workspace_dir))
    return registry

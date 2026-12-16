"""Tiered Permission Policy Engine (Deny -> Allow -> Ask) shared by CLI and Web UI.

Evaluates every ToolCall with strict precedence:
  1. DENY  - hard security block (destructive shell commands, secret/credential files).
             Always enforced even when interactive approval mode is off.
  2. ALLOW - safe read-only tools and vetted read-only shell commands (auto-approved
             without prompting, rejecting shell chaining/redirection tricks).
  3. ASK   - mutating tools and non-allowlisted shell commands (require confirmation
             when approval mode is enabled).
"""

from __future__ import annotations

import fnmatch
import json
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from small_agent.schema import ToolCall

PermissionDecision = Literal["allow", "ask", "deny"]

# Shell metacharacters that can chain or redirect a seemingly safe command
_SHELL_CHAIN_RE = re.compile(r"(;|&&|\|\||\||`|\$\(|>|<|\n|\r)")

DEFAULT_PROTECTED_FILE_PATTERNS = (
    ".env",
    "*.env",
    ".env.*",
    "id_rsa",
    "id_ed25519",
    "*.pem",
    "*.key",
    ".git/config",
    "credentials.json",
)

DEFAULT_SAFE_ENV_EXCEPTIONS = (
    ".env.example",
    ".env.sample",
    ".env.template",
)

DEFAULT_DENY_SHELL_PATTERNS = (
    (r"rm\s+-[a-zA-Z]*r[a-zA-Z]*f.*\s+(/|~|\.\.)", "recursive forced delete targeting root/home/parent"),
    (r"rm\s+-[a-zA-Z]*f[a-zA-Z]*r.*\s+(/|~|\.\.)", "recursive forced delete targeting root/home/parent"),
    (r"(curl|wget)\b.*\|\s*(sh|bash|zsh)\b", "piping remote script directly into a shell"),
    (r"\b(mkfs|dd\s+if=|shutdown|reboot|halt)\b", "destructive system/disk command"),
    (r"chmod\s+-R\s+777\s+/", "recursive chmod 777 on root path"),
    (r"\b(cat|head|tail|less|more|sed|awk|grep)\b.*\s\.env\b", "reading .env secrets via shell"),
)

DEFAULT_ALLOW_SHELL_PREFIXES = (
    "git status",
    "git diff",
    "git log",
    "git branch",
    "git show",
    "ls",
    "pwd",
    "whoami",
    "which ",
    "python3 --version",
    "python --version",
    "python3 -m unittest",
    "python -m unittest",
    "pytest",
)

DEFAULT_ALLOW_TOOLS = frozenset(
    {
        "list_dir",
        "find_files",
        "grep_search",
        "read_file",
        "recall",
        "remember",
        "forget",
        "load_skill",
        "update_plan",
        "delegate_task",
    }
)

DEFAULT_ASK_TOOLS = frozenset({"write_file", "edit_file", "run_shell"})


@dataclass
class PermissionResult:
    decision: PermissionDecision
    reason: str
    rule: str = ""


@dataclass
class PermissionPolicy:
    """Configurable Allow / Ask / Deny policy for Agent tool calls."""

    allow_tools: set[str] = field(default_factory=lambda: set(DEFAULT_ALLOW_TOOLS))
    deny_tools: set[str] = field(default_factory=set)
    ask_tools: set[str] = field(default_factory=lambda: set(DEFAULT_ASK_TOOLS))
    allow_shell_prefixes: list[str] = field(
        default_factory=lambda: list(DEFAULT_ALLOW_SHELL_PREFIXES)
    )
    deny_shell_patterns: list[tuple[str, str]] = field(
        default_factory=lambda: list(DEFAULT_DENY_SHELL_PATTERNS)
    )
    protected_file_patterns: list[str] = field(
        default_factory=lambda: list(DEFAULT_PROTECTED_FILE_PATTERNS)
    )
    safe_file_exceptions: list[str] = field(
        default_factory=lambda: list(DEFAULT_SAFE_ENV_EXCEPTIONS)
    )

    @classmethod
    def from_json_file(cls, path: str | Path) -> PermissionPolicy:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        policy = cls()
        if "allow_tools" in data:
            policy.allow_tools.update(str(t) for t in data["allow_tools"])
        if "deny_tools" in data:
            policy.deny_tools.update(str(t) for t in data["deny_tools"])
        if "ask_tools" in data:
            policy.ask_tools.update(str(t) for t in data["ask_tools"])
        if "allow_shell_prefixes" in data:
            policy.allow_shell_prefixes.extend(str(p) for p in data["allow_shell_prefixes"])
        if "deny_shell_patterns" in data:
            for item in data["deny_shell_patterns"]:
                if isinstance(item, dict):
                    policy.deny_shell_patterns.append(
                        (str(item["pattern"]), str(item.get("reason", "blocked by policy")))
                    )
                else:
                    policy.deny_shell_patterns.append((str(item), "blocked by policy"))
        if "protected_file_patterns" in data:
            policy.protected_file_patterns.extend(
                str(p) for p in data["protected_file_patterns"]
            )
        return policy

    def _is_protected_path(self, raw_path: str) -> str | None:
        cleaned = raw_path.strip().replace("\\", "/")
        if not cleaned:
            return None
        normalized = posixpath.normpath(cleaned).lstrip("/")
        basename = posixpath.basename(normalized)
        if basename in self.safe_file_exceptions or normalized in self.safe_file_exceptions:
            return None
        for pat in self.protected_file_patterns:
            if (
                fnmatch.fnmatch(basename, pat)
                or fnmatch.fnmatch(normalized, pat)
                or ("/" in pat and fnmatch.fnmatch(normalized, f"*/{pat}"))
            ):
                return pat
        return None

    def evaluate(self, tool_call: ToolCall) -> PermissionResult:
        name = tool_call.name
        args = tool_call.arguments or {}

        # 1. Explicit tool denylist
        if name in self.deny_tools:
            return PermissionResult(
                decision="deny",
                reason=f"Tool '{name}' is explicitly blocked by security policy.",
                rule="deny_tools",
            )

        # 2. Protected file check on file tools (blocks reading/modifying secrets)
        if name in ("read_file", "write_file", "edit_file") and "path" in args:
            matched_pat = self._is_protected_path(str(args["path"]))
            if matched_pat is not None:
                return PermissionResult(
                    decision="deny",
                    reason=(
                        f"Access to protected file '{args['path']}' "
                        f"(matched '{matched_pat}') is denied by security policy."
                    ),
                    rule=f"protected_file:{matched_pat}",
                )

        # 3. Shell command policy evaluation (Deny -> Safe Allow -> Ask)
        if name == "run_shell":
            cmd = str(args.get("command", "")).strip()
            for pattern, reason in self.deny_shell_patterns:
                if re.search(pattern, cmd, re.IGNORECASE):
                    return PermissionResult(
                        decision="deny",
                        reason=f"Dangerous shell command blocked ({reason}): {cmd}",
                        rule=f"deny_shell:{pattern}",
                    )

            # Only auto-allow simple, unchained read-only commands
            if cmd and not _SHELL_CHAIN_RE.search(cmd):
                for prefix in self.allow_shell_prefixes:
                    clean_prefix = prefix.strip()
                    if cmd == clean_prefix or cmd.startswith(clean_prefix + " ") or (
                        prefix.endswith(" ") and cmd.startswith(prefix)
                    ):
                        return PermissionResult(
                            decision="allow",
                            reason=f"Read-only shell command allowed by prefix '{clean_prefix}'.",
                            rule=f"allow_shell:{clean_prefix}",
                        )

            return PermissionResult(
                decision="ask",
                reason=f"Shell command requires user confirmation: {cmd}",
                rule="ask_shell",
            )

        # 4. Mutating / ask tools
        if name in self.ask_tools:
            return PermissionResult(
                decision="ask",
                reason=f"Mutating tool '{name}' requires user confirmation.",
                rule=f"ask_tool:{name}",
            )

        # 5. Explicitly allowed read-only / workspace tools
        if name in self.allow_tools:
            return PermissionResult(
                decision="allow",
                reason=f"Tool '{name}' is in the allowlist.",
                rule=f"allow_tool:{name}",
            )

        # 6. Unknown / external (e.g. MCP) tools default to `ask` when approval is on
        return PermissionResult(
            decision="ask",
            reason=f"External tool '{name}' requires user confirmation.",
            rule="ask_default",
        )

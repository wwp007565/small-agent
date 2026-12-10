"""Token-aware auto-compacting memory (Summary + Recent Window).

Extends SessionMemory while keeping the exact BaseMemory contract,
so Agent.run() does not need any modifications.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from small_agent.llm.base import BaseLLMClient
from small_agent.memory.session import SessionMemory
from small_agent.schema import Message

COMPACTION_SYSTEM_PROMPT = (
    "You are a precise conversation summarizer for an AI coding assistant. "
    "Merge the previous summary (if any) and the older conversation messages into "
    "a concise, factual working summary. Preserve: user goals, preferences, key facts, "
    "file paths created/modified, important tool findings, decisions, and unresolved tasks. "
    "Do not invent information. Keep it compact and structured."
)


def estimate_tokens(text: str) -> int:
    """Zero-dependency token estimator that handles both English and CJK text."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    # Rough rule of thumb: ~4 ASCII chars/token, ~1.5 CJK chars/token
    return max(1, int(ascii_chars / 4 + non_ascii_chars / 1.5))


def estimate_message_tokens(msg: Message) -> int:
    """Estimate token count for a single Message including tool calls."""
    tokens = 4  # per-message framing overhead
    tokens += estimate_tokens(msg.content)
    for tc in msg.tool_calls:
        tokens += estimate_tokens(tc.name)
        args_text = tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False)
        tokens += estimate_tokens(args_text) + 6
    return tokens


class CompactingMemory(SessionMemory):
    """Automatically summarizes older turns when estimated tokens exceed `max_tokens`.

    Layout returned by `get_messages()`:
        [system_prompt, (optional) summary_message, ...recent_messages]
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        system_prompt: str | None = None,
        max_tokens: int = 6000,
        keep_recent: int = 8,
        max_messages: int | None = None,
        on_compact: Callable[[int, int, str], None] | None = None,
        dynamic_context_provider: Callable[[], str] | None = None,
    ) -> None:
        super().__init__(
            system_prompt=system_prompt,
            max_messages=max_messages,
            dynamic_context_provider=dynamic_context_provider,
        )
        self.llm = llm
        self.max_tokens = max(200, max_tokens)
        self.keep_recent = max(2, keep_recent)
        self.on_compact = on_compact
        self.summary: str = ""
        self.compaction_count: int = 0
        self._is_compacting = False

    def estimated_tokens(self) -> int:
        total = estimate_tokens(self.system_prompt or "")
        if self.summary:
            total += estimate_tokens(self.summary) + 16
        total += sum(estimate_message_tokens(m) for m in self._messages)
        return total

    def get_messages(self) -> list[Message]:
        if not self._is_compacting and self.estimated_tokens() > self.max_tokens:
            self.compact_now()

        history = list(self._messages)
        if self.max_messages is not None and len(history) > self.max_messages:
            history = history[-self.max_messages :]
            while history and history[0].role == "tool":
                history.pop(0)

        result: list[Message] = []
        sys_content = self._build_system_content()
        if sys_content:
            result.append(Message(role="system", content=sys_content))
        if self.summary:
            result.append(
                Message(
                    role="system",
                    content=(
                        "[Earlier Conversation Summary — compacted automatically]\n"
                        f"{self.summary}"
                    ),
                )
            )
        result.extend(history)
        return result

    def compact_now(self, force: bool = False) -> bool:
        """Compact older messages into `self.summary`. Returns True if compaction occurred."""
        if self._is_compacting:
            return False

        keep = 2 if force else self.keep_recent
        if len(self._messages) <= keep:
            return False

        split_idx = len(self._messages) - keep
        # Never cut between an assistant(tool_calls) message and its tool responses
        while split_idx < len(self._messages) and self._messages[split_idx].role == "tool":
            split_idx += 1
        if split_idx <= 0 or split_idx >= len(self._messages):
            return False

        to_compact = self._messages[:split_idx]
        to_keep = self._messages[split_idx:]
        before_tokens = self.estimated_tokens()

        self._is_compacting = True
        try:
            new_summary = self._summarize(self.summary, to_compact)
        except Exception:
            # Never crash the main Agent loop if the summarization call fails
            return False
        finally:
            self._is_compacting = False

        if not new_summary.strip():
            return False

        self.summary = new_summary.strip()
        self._messages = to_keep
        self.compaction_count += 1
        after_tokens = self.estimated_tokens()

        if self.on_compact is not None:
            self.on_compact(before_tokens, after_tokens, self.summary)
        return True

    def _summarize(self, existing_summary: str, messages: list[Message]) -> str:
        lines: list[str] = []
        if existing_summary:
            lines.append(f"## Previous Summary\n{existing_summary}\n")
        lines.append("## Older Messages to Merge")
        for msg in messages:
            if msg.role == "assistant" and msg.tool_calls:
                calls = ", ".join(
                    f"{tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})"
                    for tc in msg.tool_calls
                )
                text = f"{msg.content} [tool_calls: {calls}]".strip()
            elif msg.role == "tool":
                preview = msg.content[:600] + ("..." if len(msg.content) > 600 else "")
                text = f"[{msg.name or 'tool'} result]: {preview}"
            else:
                text = msg.content
            lines.append(f"- {msg.role}: {text}")

        prompt_messages = [
            Message(role="system", content=COMPACTION_SYSTEM_PROMPT),
            Message(role="user", content="\n".join(lines)),
        ]
        response = self.llm.chat(messages=prompt_messages, tools=None)
        return response.content

    def clear(self) -> None:
        super().clear()
        self.summary = ""
        self.compaction_count = 0

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "system_prompt": self.system_prompt,
            "summary": self.summary,
            "messages": [msg.to_dict() for msg in self._messages],
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load_with_llm(
        cls,
        path: str | Path,
        llm: BaseLLMClient,
        max_tokens: int = 6000,
        keep_recent: int = 8,
        on_compact: Callable[[int, int, str], None] | None = None,
        dynamic_context_provider: Callable[[], str] | None = None,
    ) -> CompactingMemory:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        memory = cls(
            llm=llm,
            system_prompt=data.get("system_prompt"),
            max_tokens=max_tokens,
            keep_recent=keep_recent,
            on_compact=on_compact,
            dynamic_context_provider=dynamic_context_provider,
        )
        memory.summary = data.get("summary", "") or ""
        for item in data.get("messages", []):
            memory.add(Message.from_dict(item))
        return memory

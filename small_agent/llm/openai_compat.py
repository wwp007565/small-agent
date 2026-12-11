"""OpenAI-compatible Chat Completions client built with Python stdlib.

Supports both blocking JSON responses (`chat`) and Server-Sent Events streaming
(`chat_stream`) with incremental `tool_calls` assembly and structured `LLMError`
classification for retry/fallback middleware.
Works with OpenAI, DeepSeek, Qwen (DashScope), SiliconFlow, OpenRouter,
Ollama (/v1), vLLM, Gemini OpenAI-compat endpoints, etc.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Iterator

from small_agent.llm.base import BaseLLMClient
from small_agent.schema import (
    LLMResponse,
    Message,
    StreamEvent,
    ToolCall,
    ToolCallStreamAssembler,
    Usage,
)

RETRYABLE_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class LLMError(RuntimeError):
    """Structured error raised when an LLM HTTP request or SSE stream fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
        is_retryable: bool = False,
        partial_stream: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.is_retryable = is_retryable
        self.partial_stream = partial_stream


def _parse_retry_after(headers: Any) -> float | None:
    if headers is None:
        return None
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    try:
        seconds = float(str(raw).strip())
        return seconds if seconds >= 0 else None
    except ValueError:
        return None


class OpenAICompatClient(BaseLLMClient):
    """Zero-dependency HTTP client for `/chat/completions` endpoints."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        temperature: float | None = 0.2,
        timeout: float = 60.0,
        extra_headers: dict[str, str] | None = None,
        include_stream_usage: bool = True,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.extra_headers = extra_headers or {}
        self.include_stream_usage = include_stream_usage

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def _build_request(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        stream: bool,
        include_usage: bool = False,
    ) -> urllib.request.Request:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [msg.to_openai_dict() for msg in messages],
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if stream:
            payload["stream"] = True
            if include_usage:
                payload["stream_options"] = {"include_usage": True}

        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)

        return urllib.request.Request(
            url=self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        req = self._build_request(messages=messages, tools=tools, stream=False)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise LLMError(
                f"Network error calling {self.endpoint}: {reason}",
                is_retryable=True,
            ) from exc

        try:
            data = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise LLMError(
                f"Invalid JSON response from LLM: {raw_body[:300]}",
                is_retryable=True,
            ) from exc

        return self._parse_response(data)

    def chat_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream SSE chunks from `/chat/completions` and assemble `tool_calls` incrementally."""
        req = self._build_request(
            messages=messages,
            tools=tools,
            stream=True,
            include_usage=self.include_stream_usage,
        )

        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            err = self._http_error(exc)
            # Some OpenAI-compatible gateways reject `stream_options`; retry once without it.
            if (
                exc.code == 400
                and self.include_stream_usage
                and "stream_options" in str(err)
            ):
                self.include_stream_usage = False
                retry_req = self._build_request(
                    messages=messages,
                    tools=tools,
                    stream=True,
                    include_usage=False,
                )
                try:
                    resp = urllib.request.urlopen(retry_req, timeout=self.timeout)
                except urllib.error.HTTPError as retry_exc:
                    raise self._http_error(retry_exc) from retry_exc
                except (urllib.error.URLError, TimeoutError, OSError) as retry_exc:
                    reason = getattr(retry_exc, "reason", retry_exc)
                    raise LLMError(
                        f"Network error calling {self.endpoint}: {reason}",
                        is_retryable=True,
                    ) from retry_exc
            else:
                raise err from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise LLMError(
                f"Network error calling {self.endpoint}: {reason}",
                is_retryable=True,
            ) from exc

        content_parts: list[str] = []
        assembler = ToolCallStreamAssembler()
        finish_reason: str | None = None
        usage = Usage()
        emitted_any_delta = False

        try:
            with resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue

                    data_str = line[len("data:") :].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError as exc:
                        raise LLMError(
                            f"Invalid SSE JSON chunk: {data_str[:300]}",
                            is_retryable=not emitted_any_delta,
                            partial_stream=emitted_any_delta,
                        ) from exc

                    # Usage may arrive on a trailing chunk whose `choices` list is empty
                    raw_usage = chunk.get("usage")
                    if isinstance(raw_usage, dict):
                        usage = Usage(
                            prompt_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
                            completion_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
                            total_tokens=int(raw_usage.get("total_tokens", 0) or 0),
                        )

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue

                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice.get("finish_reason")

                    delta = choice.get("delta") or {}

                    reasoning_delta = delta.get("reasoning_content")
                    if reasoning_delta:
                        emitted_any_delta = True
                        yield StreamEvent(type="reasoning_delta", text=str(reasoning_delta))

                    text_delta = delta.get("content")
                    if text_delta:
                        emitted_any_delta = True
                        text_str = str(text_delta)
                        content_parts.append(text_str)
                        yield StreamEvent(type="text_delta", text=text_str)

                    for delta_tc in delta.get("tool_calls") or []:
                        emitted_any_delta = True
                        yield assembler.feed(delta_tc)
        except LLMError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise LLMError(
                f"Stream interrupted calling {self.endpoint}: {reason}",
                is_retryable=not emitted_any_delta,
                partial_stream=emitted_any_delta,
            ) from exc

        final_response = LLMResponse(
            content="".join(content_parts),
            tool_calls=assembler.build(),
            finish_reason=finish_reason,
            usage=usage,
        )
        yield StreamEvent(type="done", response=final_response)

    def _http_error(self, exc: urllib.error.HTTPError) -> LLMError:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        retry_after = _parse_retry_after(getattr(exc, "headers", None))
        is_retryable = exc.code in RETRYABLE_HTTP_STATUS_CODES
        return LLMError(
            f"HTTP {exc.code} from {self.endpoint}: {err_body or exc.reason}",
            status_code=exc.code,
            retry_after=retry_after,
            is_retryable=is_retryable,
        )

    @staticmethod
    def _parse_response(data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise LLMError(f"Unexpected LLM response (missing choices): {data}")

        choice = choices[0]
        msg = choice.get("message", {}) or {}
        content = msg.get("content") or ""
        raw_tool_calls = msg.get("tool_calls") or []
        tool_calls = [ToolCall.from_openai_dict(tc) for tc in raw_tool_calls]

        raw_usage = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
            total_tokens=int(raw_usage.get("total_tokens", 0) or 0),
        )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason"),
            usage=usage,
        )

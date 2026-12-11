"""Tests for LLM exponential backoff retry, model fallback, circuit breaker, and streaming safety."""

from __future__ import annotations

import io
import os
import unittest
import urllib.error
from typing import Any, Iterator
from unittest.mock import patch

from small_agent import (
    BaseLLMClient,
    LLMError,
    LLMResponse,
    Message,
    OpenAICompatClient,
    ResilientLLMClient,
    RetryPolicy,
    StreamEvent,
)
from small_agent.config import AgentConfig


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ScriptedClient(BaseLLMClient):
    def __init__(
        self,
        model: str,
        outcomes: list[Any],
        base_url: str = "https://api.example.com/v1",
        api_key: str = "sk-same",
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self._outcomes = list(outcomes)
        self.call_count = 0

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.call_count += 1
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def chat_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[StreamEvent]:
        self.call_count += 1
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            yield from item()
            return
        if item.content:
            yield StreamEvent(type="text_delta", text=item.content)
        yield StreamEvent(type="done", response=item)


class TestResilientLLMClient(unittest.TestCase):
    def test_retry_with_429_retry_after_and_exponential_backoff(self) -> None:
        sleeps: list[float] = []
        retries: list[tuple[str, int, float]] = []

        primary = _ScriptedClient(
            "deepseek-v4-pro",
            [
                LLMError("HTTP 429", status_code=429, retry_after=5.0, is_retryable=True),
                LLMError("HTTP 503", status_code=503, is_retryable=True),
                LLMResponse(content="recovered!"),
            ],
        )
        client = ResilientLLMClient(
            clients=[primary],
            retry_policy=RetryPolicy(max_retries=3, base_delay=1.0, max_delay=16.0, jitter=False),
            on_retry=lambda m, att, _mx, d, _e: retries.append((m, att, d)),
            sleep_fn=sleeps.append,
        )

        resp = client.chat([Message(role="user", content="hi")])
        self.assertEqual(resp.content, "recovered!")
        self.assertEqual(primary.call_count, 3)
        # Attempt 0: base=1.0, Retry-After=5.0 -> 5.0; Attempt 1: base*2^1=2.0 -> 2.0
        self.assertEqual(sleeps, [5.0, 2.0])
        self.assertEqual(len(retries), 2)

    def test_400_bad_request_does_not_retry_or_trip_breaker(self) -> None:
        sleeps: list[float] = []
        primary = _ScriptedClient(
            "deepseek-v4-pro",
            [LLMError("HTTP 400 invalid param", status_code=400, is_retryable=False)],
        )
        fallback = _ScriptedClient("deepseek-flash", [LLMResponse(content="should not run")])

        client = ResilientLLMClient(
            clients=[primary, fallback],
            retry_policy=RetryPolicy(max_retries=3, jitter=False),
            failure_threshold=1,
            sleep_fn=sleeps.append,
        )

        with self.assertRaises(LLMError) as ctx:
            client.chat([Message(role="user", content="hi")])
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertEqual(primary.call_count, 1)
        self.assertEqual(fallback.call_count, 0)
        self.assertEqual(sleeps, [])
        self.assertEqual(client.breaker_states()["deepseek-v4-pro"], "closed")

    def test_fallback_when_primary_exhausts_retries(self) -> None:
        fallbacks: list[tuple[str, str]] = []
        primary = _ScriptedClient(
            "deepseek-v4-pro",
            [
                LLMError("HTTP 503", status_code=503, is_retryable=True),
                LLMError("HTTP 503", status_code=503, is_retryable=True),
            ],
        )
        backup = _ScriptedClient(
            "deepseek-flash",
            [LLMResponse(content="served by fallback")],
        )

        client = ResilientLLMClient(
            clients=[primary, backup],
            retry_policy=RetryPolicy(max_retries=1, base_delay=0.1, jitter=False),
            on_fallback=lambda f, t, _e: fallbacks.append((f, t)),
            sleep_fn=lambda _d: None,
        )

        resp = client.chat([Message(role="user", content="hi")])
        self.assertEqual(resp.content, "served by fallback")
        self.assertEqual(primary.call_count, 2)
        self.assertEqual(backup.call_count, 1)
        self.assertEqual(fallbacks, [("deepseek-v4-pro", "deepseek-flash")])

    def test_circuit_breaker_skips_open_primary_then_recovers_on_half_open(self) -> None:
        clock = _FakeClock()
        skips: list[str] = []

        primary = _ScriptedClient(
            "deepseek-v4-pro",
            [
                # Call 1 & Call 2 fail -> opens circuit (failure_threshold=2)
                LLMError("HTTP 503", status_code=503, is_retryable=True),
                LLMError("HTTP 503", status_code=503, is_retryable=True),
                # Call 4 (after cooldown) half-open probe fails -> re-opens & falls back
                LLMError("HTTP 503", status_code=503, is_retryable=True),
                # Call 5 (after second cooldown) half-open probe succeeds -> closes circuit!
                LLMResponse(content="primary back online"),
            ],
        )
        backup = _ScriptedClient(
            "deepseek-flash",
            [
                LLMResponse(content="fb-1"),
                LLMResponse(content="fb-2"),
                LLMResponse(content="fb-3-skipped-primary"),
                LLMResponse(content="fb-4-probe-failed"),
            ],
        )

        client = ResilientLLMClient(
            clients=[primary, backup],
            retry_policy=RetryPolicy(max_retries=0),
            failure_threshold=2,
            cooldown_seconds=60.0,
            on_circuit_skip=lambda m, _rem: skips.append(m),
            clock_fn=clock,
            sleep_fn=lambda _d: None,
        )

        # Two consecutive failures trip primary breaker, both calls succeed via backup
        self.assertEqual(client.chat([Message(role="user", content="1")]).content, "fb-1")
        self.assertEqual(client.chat([Message(role="user", content="2")]).content, "fb-2")
        self.assertEqual(client.breaker_states()["deepseek-v4-pro"], "open")

        # Call 3 within cooldown: primary is skipped completely (call_count stays 2)
        clock.advance(10.0)
        self.assertEqual(client.chat([Message(role="user", content="3")]).content, "fb-3-skipped-primary")
        self.assertEqual(primary.call_count, 2)
        self.assertEqual(skips, ["deepseek-v4-pro"])

        # Call 4 after cooldown: half-open probe fails -> seamlessly falls back without interrupting!
        clock.advance(55.0)
        self.assertEqual(client.breaker_states()["deepseek-v4-pro"], "half_open")
        self.assertEqual(client.chat([Message(role="user", content="4")]).content, "fb-4-probe-failed")
        self.assertEqual(primary.call_count, 3)
        self.assertEqual(client.breaker_states()["deepseek-v4-pro"], "open")

        # Call 5 after next cooldown: half-open probe succeeds -> primary restored to closed!
        clock.advance(65.0)
        self.assertEqual(client.chat([Message(role="user", content="5")]).content, "primary back online")
        self.assertEqual(client.breaker_states()["deepseek-v4-pro"], "closed")

    def test_all_breakers_open_gracefully_tries_soonest_recovering(self) -> None:
        clock = _FakeClock()
        primary = _ScriptedClient(
            "m1",
            [
                LLMError("503", status_code=503, is_retryable=True),
                LLMResponse(content="m1-graceful-probe"),
            ],
        )
        backup = _ScriptedClient(
            "m2",
            [LLMError("503", status_code=503, is_retryable=True)],
        )
        client = ResilientLLMClient(
            clients=[primary, backup],
            retry_policy=RetryPolicy(max_retries=0),
            failure_threshold=1,
            cooldown_seconds=60.0,
            clock_fn=clock,
            sleep_fn=lambda _d: None,
        )

        # Call 1 fails both -> both open
        with self.assertRaises(LLMError):
            client.chat([Message(role="user", content="1")])
        self.assertEqual(client.breaker_states(), {"m1": "open", "m2": "open"})

        # Call 2 within cooldown still gracefully probes soonest client instead of hard-failing
        clock.advance(5.0)
        resp = client.chat([Message(role="user", content="2")])
        self.assertEqual(resp.content, "m1-graceful-probe")
        self.assertEqual(client.breaker_states()["m1"], "closed")

    def test_stream_retries_before_first_token_but_aborts_mid_stream(self) -> None:
        # Case A: failure BEFORE first delta -> transparently falls back to backup stream
        primary_a = _ScriptedClient(
            "deepseek-v4-pro",
            [LLMError("HTTP 429", status_code=429, is_retryable=True)],
        )
        backup_a = _ScriptedClient(
            "deepseek-flash",
            [LLMResponse(content="clean fallback stream")],
        )
        resilient_a = ResilientLLMClient(
            clients=[primary_a, backup_a],
            retry_policy=RetryPolicy(max_retries=0),
            sleep_fn=lambda _d: None,
        )
        events = list(resilient_a.chat_stream([Message(role="user", content="hi")]))
        self.assertEqual(events[-1].response.content, "clean fallback stream")  # type: ignore[union-attr]

        # Case B: failure AFTER emitting partial delta -> MUST NOT retry or fallback
        def broken_stream() -> Iterator[StreamEvent]:
            yield StreamEvent(type="text_delta", text="halfway...")
            raise LLMError("Stream dropped", is_retryable=False, partial_stream=True)

        primary_b = _ScriptedClient("deepseek-v4-pro", [broken_stream])
        backup_b = _ScriptedClient("deepseek-flash", [LLMResponse(content="should not replay")])
        resilient_b = ResilientLLMClient(
            clients=[primary_b, backup_b],
            retry_policy=RetryPolicy(max_retries=2),
            sleep_fn=lambda _d: None,
        )

        emitted: list[str] = []
        with self.assertRaises(LLMError) as ctx:
            for ev in resilient_b.chat_stream([Message(role="user", content="hi")]):
                if ev.type == "text_delta":
                    emitted.append(ev.text)

        self.assertEqual(emitted, ["halfway..."])
        self.assertTrue(ctx.exception.partial_stream)
        self.assertEqual(primary_b.call_count, 1)
        self.assertEqual(backup_b.call_count, 0)

    def test_openai_compat_populates_retry_after_and_retryable_flag(self) -> None:
        def fake_429(req: Any, timeout: float = 0) -> None:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=429,
                msg="Too Many Requests",
                hdrs={"Retry-After": "3.5"},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "rate_limit"}'),
            )

        client = OpenAICompatClient(api_key="sk-test", base_url="https://api.example.com/v1")
        with patch("urllib.request.urlopen", side_effect=fake_429):
            with self.assertRaises(LLMError) as ctx:
                client.chat([Message(role="user", content="hi")])

        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(ctx.exception.retry_after, 3.5)
        self.assertTrue(ctx.exception.is_retryable)

    def test_config_reads_fallback_and_retry_env_vars(self) -> None:
        env = {
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_FALLBACK_MODELS": "deepseek-flash, qwen-plus",
            "LLM_MAX_RETRIES": "4",
            "LLM_RETRY_BASE_DELAY": "0.5",
            "LLM_RETRY_MAX_DELAY": "12.0",
            "LLM_CB_FAILURE_THRESHOLD": "2",
            "LLM_CB_COOLDOWN": "30",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = AgentConfig.from_env("/nonexistent/.env")
        self.assertEqual(cfg.fallback_models, ["deepseek-flash", "qwen-plus"])
        self.assertEqual(cfg.llm_max_retries, 4)
        self.assertEqual(cfg.llm_retry_base_delay, 0.5)
        self.assertEqual(cfg.llm_retry_max_delay, 12.0)
        self.assertEqual(cfg.llm_cb_failure_threshold, 2)
        self.assertEqual(cfg.llm_cb_cooldown, 30.0)


if __name__ == "__main__":
    unittest.main()

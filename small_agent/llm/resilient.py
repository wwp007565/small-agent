"""Resilience middleware for BaseLLMClient: exponential backoff, fallback, and circuit breaking.

Wraps one or more `BaseLLMClient` instances transparently using the Decorator Pattern:
  - Exponential backoff with Equal Jitter + HTTP `Retry-After` support
  - Ordered model/endpoint fallback when retries are exhausted
  - Per-model thread-safe Circuit Breaker (Closed / Open / Half-Open) that skips
    unhealthy primaries with 0 latency when fallbacks exist, and gracefully falls back
    to the soonest-recovering client if all breakers are open
  - Streaming safety: retries/fallbacks transparently BEFORE the first token is emitted,
    and aborts cleanly without replaying if a stream breaks mid-output
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from small_agent.llm.base import BaseLLMClient
from small_agent.llm.openai_compat import LLMError
from small_agent.schema import LLMResponse, Message, StreamEvent


@dataclass
class RetryPolicy:
    """Controls exponential backoff retry behavior for transient LLM errors."""

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 16.0
    jitter: bool = True

    def compute_delay(
        self,
        attempt: int,
        retry_after: float | None = None,
        rand_fn: Callable[[float, float], float] = random.uniform,
    ) -> float:
        """Compute backoff delay in seconds using Equal Jitter + optional Retry-After."""
        raw = min(self.max_delay, self.base_delay * (2 ** max(0, attempt)))
        delay = raw * rand_fn(0.5, 1.0) if self.jitter else raw
        if retry_after is not None and retry_after > 0:
            delay = min(self.max_delay, max(delay, retry_after))
        return max(0.0, delay)


class CircuitBreaker:
    """Thread-safe per-client 3-state circuit breaker (closed -> open -> half_open)."""

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._state: str = "closed"  # "closed" | "open" | "half_open"
        self._consecutive_failures: int = 0
        self._opened_at: float | None = None
        self._probe_in_flight: bool = False

    @property
    def state(self) -> str:
        with self._lock:
            if self._state == "open" and self._cooldown_elapsed_unlocked():
                return "half_open"
            return self._state

    def _cooldown_elapsed_unlocked(self) -> bool:
        if self._opened_at is None:
            return True
        return (self._clock() - self._opened_at) >= self.cooldown_seconds

    def remaining_cooldown(self) -> float:
        with self._lock:
            if self._state != "open" or self._opened_at is None:
                return 0.0
            return max(0.0, self.cooldown_seconds - (self._clock() - self._opened_at))

    def allow_request(self) -> tuple[bool, bool]:
        """Return `(allowed, is_probe)`.

        In `half_open`, only a single concurrent probe is allowed through; other
        concurrent callers are skipped to fallbacks until the probe finishes.
        """
        with self._lock:
            if self._state == "closed":
                return True, False
            if self._state == "open":
                if self._cooldown_elapsed_unlocked():
                    self._state = "half_open"
                    self._probe_in_flight = True
                    return True, True
                return False, False
            # half_open
            if not self._probe_in_flight:
                self._probe_in_flight = True
                return True, True
            return False, False

    def record_success(self) -> None:
        with self._lock:
            self._state = "closed"
            self._consecutive_failures = 0
            self._opened_at = None
            self._probe_in_flight = False

    def record_failure(self, is_probe: bool = False) -> None:
        with self._lock:
            self._probe_in_flight = False
            self._consecutive_failures += 1
            if is_probe or self._consecutive_failures >= self.failure_threshold:
                self._state = "open"
                self._opened_at = self._clock()


def _client_label(client: BaseLLMClient, index: int) -> str:
    model = getattr(client, "model", None)
    if model:
        return str(model)
    return f"{client.__class__.__name__}[{index}]"


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, LLMError):
        return exc.is_retryable and not exc.partial_stream
    return isinstance(exc, (TimeoutError, ConnectionError))


def _can_fallback_on_error(
    exc: Exception,
    current_client: BaseLLMClient,
    next_client: BaseLLMClient,
) -> bool:
    """Decide whether a non-retryable error should try the next client or fail fast."""
    if not isinstance(exc, LLMError):
        return True
    if exc.partial_stream:
        return False
    if exc.is_retryable:
        return True
    # 404 (e.g. model unavailable) -> try next model
    if exc.status_code == 404:
        return True
    # 401/403 -> only fallback if the next client uses a different endpoint or key
    if exc.status_code in (401, 403):
        cur_cred = (getattr(current_client, "base_url", None), getattr(current_client, "api_key", None))
        nxt_cred = (getattr(next_client, "base_url", None), getattr(next_client, "api_key", None))
        return cur_cred != nxt_cred
    # 400 Bad Request (malformed messages/prompt) -> fail fast
    return False


def _should_count_for_breaker(exc: Exception) -> bool:
    """Do not trip the circuit breaker on client-side 400 validation errors."""
    if isinstance(exc, LLMError):
        if exc.status_code == 400:
            return False
        return True
    return True


class ResilientLLMClient(BaseLLMClient):
    """Wraps ordered LLM clients with exponential backoff retry, fallback, and circuit breaking."""

    def __init__(
        self,
        clients: list[BaseLLMClient],
        retry_policy: RetryPolicy | None = None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        on_retry: Callable[[str, int, int, float, Exception], None] | None = None,
        on_fallback: Callable[[str, str, Exception], None] | None = None,
        on_circuit_skip: Callable[[str, float], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        rand_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if not clients:
            raise ValueError("ResilientLLMClient requires at least one underlying client.")
        self.clients = list(clients)
        self.retry_policy = retry_policy or RetryPolicy()
        self.on_retry = on_retry
        self.on_fallback = on_fallback
        self.on_circuit_skip = on_circuit_skip
        self._sleep = sleep_fn
        self._rand = rand_fn
        self.breakers = [
            CircuitBreaker(
                failure_threshold=failure_threshold,
                cooldown_seconds=cooldown_seconds,
                clock_fn=clock_fn,
            )
            for _ in self.clients
        ]

    @property
    def model(self) -> str:
        return _client_label(self.clients[0], 0)

    def breaker_states(self) -> dict[str, str]:
        return {
            _client_label(c, idx): self.breakers[idx].state
            for idx, c in enumerate(self.clients)
        }

    def _select_candidates(self) -> list[tuple[int, BaseLLMClient, bool]]:
        """Return ordered `(client_idx, client, is_probe)` candidates for this call.

        - Single-client mode never hard-blocks on circuit open (graceful local CLI UX).
        - Multi-client mode skips open circuits with 0 latency; if *all* clients are open,
          gracefully picks the one with the smallest remaining cooldown as a last-resort attempt.
        """
        if len(self.clients) == 1:
            return [(0, self.clients[0], False)]

        candidates: list[tuple[int, BaseLLMClient, bool]] = []
        skipped: list[tuple[float, int]] = []
        for idx, client in enumerate(self.clients):
            allowed, is_probe = self.breakers[idx].allow_request()
            if allowed:
                candidates.append((idx, client, is_probe))
            else:
                rem = self.breakers[idx].remaining_cooldown()
                skipped.append((rem, idx))
                if self.on_circuit_skip is not None:
                    self.on_circuit_skip(_client_label(client, idx), rem)

        if not candidates and skipped:
            # All circuits open -> gracefully try the soonest-recovering client
            skipped.sort(key=lambda pair: pair[0])
            best_idx = skipped[0][1]
            candidates.append((best_idx, self.clients[best_idx], True))

        return candidates

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        candidates = self._select_candidates()
        last_error: Exception | None = None

        for pos, (idx, client, is_probe) in enumerate(candidates):
            label = _client_label(client, idx)
            breaker = self.breakers[idx]
            max_attempts = max(1, self.retry_policy.max_retries + 1)

            for attempt in range(max_attempts):
                try:
                    response = client.chat(messages=messages, tools=tools)
                    breaker.record_success()
                    return response
                except Exception as exc:
                    last_error = exc
                    retryable = _is_retryable_error(exc)
                    if retryable and attempt < max_attempts - 1:
                        retry_after = exc.retry_after if isinstance(exc, LLMError) else None
                        delay = self.retry_policy.compute_delay(
                            attempt=attempt,
                            retry_after=retry_after,
                            rand_fn=self._rand,
                        )
                        if self.on_retry is not None:
                            self.on_retry(label, attempt + 1, self.retry_policy.max_retries, delay, exc)
                        if delay > 0:
                            self._sleep(delay)
                        continue

                    if _should_count_for_breaker(exc):
                        breaker.record_failure(is_probe=is_probe)

                    # Check whether we should try the next candidate client
                    has_next = pos + 1 < len(candidates)
                    if has_next:
                        next_idx, next_client, _ = candidates[pos + 1]
                        if _can_fallback_on_error(exc, client, next_client):
                            if self.on_fallback is not None:
                                self.on_fallback(label, _client_label(next_client, next_idx), exc)
                            break
                    raise

        assert last_error is not None
        raise last_error

    def chat_stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[StreamEvent]:
        candidates = self._select_candidates()
        last_error: Exception | None = None

        for pos, (idx, client, is_probe) in enumerate(candidates):
            label = _client_label(client, idx)
            breaker = self.breakers[idx]
            max_attempts = max(1, self.retry_policy.max_retries + 1)

            for attempt in range(max_attempts):
                emitted_any_delta = False
                try:
                    for event in client.chat_stream(messages=messages, tools=tools):
                        if event.type in ("text_delta", "reasoning_delta", "tool_call_delta"):
                            emitted_any_delta = True
                        yield event
                    breaker.record_success()
                    return
                except Exception as exc:
                    if emitted_any_delta and isinstance(exc, LLMError) and not exc.partial_stream:
                        exc = LLMError(
                            str(exc),
                            status_code=exc.status_code,
                            retry_after=exc.retry_after,
                            is_retryable=False,
                            partial_stream=True,
                        )
                    elif emitted_any_delta and not isinstance(exc, LLMError):
                        exc = LLMError(
                            f"Stream interrupted after partial output: {exc}",
                            is_retryable=False,
                            partial_stream=True,
                        )

                    last_error = exc
                    # Never replay once any delta has already been yielded to caller
                    if emitted_any_delta or (isinstance(exc, LLMError) and exc.partial_stream):
                        if _should_count_for_breaker(exc):
                            breaker.record_failure(is_probe=is_probe)
                        raise exc

                    retryable = _is_retryable_error(exc)
                    if retryable and attempt < max_attempts - 1:
                        retry_after = exc.retry_after if isinstance(exc, LLMError) else None
                        delay = self.retry_policy.compute_delay(
                            attempt=attempt,
                            retry_after=retry_after,
                            rand_fn=self._rand,
                        )
                        if self.on_retry is not None:
                            self.on_retry(label, attempt + 1, self.retry_policy.max_retries, delay, exc)
                        if delay > 0:
                            self._sleep(delay)
                        continue

                    if _should_count_for_breaker(exc):
                        breaker.record_failure(is_probe=is_probe)

                    has_next = pos + 1 < len(candidates)
                    if has_next:
                        next_idx, next_client, _ = candidates[pos + 1]
                        if _can_fallback_on_error(exc, client, next_client):
                            if self.on_fallback is not None:
                                self.on_fallback(label, _client_label(next_client, next_idx), exc)
                            break
                    raise exc

        assert last_error is not None
        raise last_error

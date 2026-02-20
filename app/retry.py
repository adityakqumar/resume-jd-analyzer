"""
Retry infrastructure — production-grade resilience for LLM calls.

Provides:
  - CircuitBreaker: prevents cascading failures by short-circuiting after N failures
  - RetryTelemetry: structured metadata for every LLM call attempt
  - call_with_retry(): generic wrapper with exponential backoff + jitter + content validation
"""

from __future__ import annotations

import json
import random
import re
import time
import threading
from enum import Enum
from typing import Any, Callable, Optional, TypeVar

from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
    before_sleep_log,
    RetryError,
)
from openai import (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
)

from app.config import Settings, get_settings, logger

T = TypeVar("T")


# ──────────────────────────────────────────────────────────────
# Retry telemetry — structured metadata for observability
# ──────────────────────────────────────────────────────────────

class RetryTelemetry(BaseModel):
    """Structured metadata from a single LLM call with retry."""
    total_attempts: int = Field(default=1, description="Total attempts made (1 = no retries)")
    successful_attempt: int = Field(default=1, description="Which attempt succeeded (0 = all failed)")
    total_latency_seconds: float = Field(default=0.0, description="Wall-clock time for all attempts")
    per_attempt_latency: list[float] = Field(default_factory=list, description="Latency per attempt in seconds")
    last_error: Optional[str] = Field(default=None, description="Last error message if any attempt failed")
    used_fallback: bool = Field(default=False, description="True if final result came from fallback logic")
    json_repair_attempted: bool = Field(default=False, description="True if JSON repair was attempted")
    circuit_breaker_tripped: bool = Field(default=False, description="True if circuit breaker was open")

    @property
    def retry_count(self) -> int:
        """Number of retries (0 = success on first attempt)."""
        return max(0, self.total_attempts - 1)


# ──────────────────────────────────────────────────────────────
# Circuit breaker — prevent cascading failures
# ──────────────────────────────────────────────────────────────

class CircuitState(str, Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject calls
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreakerOpenError(Exception):
    """Raised when the circuit breaker is open and rejecting calls."""
    pass


class CircuitBreaker:
    """
    Thread-safe circuit breaker for LLM API calls.

    States:
      CLOSED   → Normal. Tracks consecutive failures.
      OPEN     → After `failure_threshold` consecutive failures, reject all calls
                 for `reset_timeout` seconds.
      HALF_OPEN → After timeout, allow ONE probe call. If it succeeds → CLOSED.
                   If it fails → OPEN again.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        reset_timeout: float = 60.0,
        name: str = "llm",
    ):
        self._name = name
        self._failure_threshold = failure_threshold
        self._reset_timeout = reset_timeout
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> CircuitState:
        with self._lock:
            if self._state == CircuitState.OPEN:
                # Check if timeout has elapsed → transition to HALF_OPEN
                if time.time() - self._last_failure_time >= self._reset_timeout:
                    self._state = CircuitState.HALF_OPEN
                    logger.info(f"Circuit breaker [{self._name}] → HALF_OPEN (probing)")
            return self._state

    def allow_request(self) -> bool:
        """Check if a request should be allowed through."""
        current = self.state
        if current == CircuitState.CLOSED:
            return True
        if current == CircuitState.HALF_OPEN:
            return True  # Allow one probe
        return False  # OPEN → reject

    def record_success(self) -> None:
        """Record a successful call."""
        with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                logger.info(f"Circuit breaker [{self._name}] → CLOSED (probe succeeded)")
            self._state = CircuitState.CLOSED
            self._failure_count = 0

    def record_failure(self, error: Optional[Exception] = None) -> None:
        """Record a failed call."""
        with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()

            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                logger.warning(
                    f"Circuit breaker [{self._name}] → OPEN (probe failed: {error})"
                )
            elif self._failure_count >= self._failure_threshold:
                self._state = CircuitState.OPEN
                logger.warning(
                    f"Circuit breaker [{self._name}] → OPEN "
                    f"(threshold {self._failure_threshold} reached)"
                )

    def reset(self) -> None:
        """Manually reset the circuit breaker to CLOSED."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._last_failure_time = 0.0


# Global circuit breaker instance
_llm_circuit_breaker: Optional[CircuitBreaker] = None


def get_circuit_breaker(settings: Optional[Settings] = None) -> CircuitBreaker:
    """Get or create the global circuit breaker instance."""
    global _llm_circuit_breaker
    if _llm_circuit_breaker is None:
        settings = settings or get_settings()
        _llm_circuit_breaker = CircuitBreaker(
            failure_threshold=settings.CIRCUIT_BREAKER_THRESHOLD,
            reset_timeout=settings.CIRCUIT_BREAKER_RESET_TIMEOUT,
            name="llm",
        )
    return _llm_circuit_breaker


# ──────────────────────────────────────────────────────────────
# JSON repair — attempt to salvage malformed LLM JSON
# ──────────────────────────────────────────────────────────────

def repair_json(raw: str) -> Optional[dict]:
    """
    Attempt to extract and repair JSON from a malformed LLM response.

    Strategies:
      1. Extract from ```json ... ``` code blocks
      2. Find the first { ... } pair
      3. Fix common issues: trailing commas, single quotes
    """
    # Strategy 1: Code block extraction
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if match:
        raw = match.group(1)

    raw = raw.strip()

    # Strategy 2: Extract first JSON object
    brace_start = raw.find("{")
    if brace_start == -1:
        return None

    # Find matching closing brace
    depth = 0
    for i, ch in enumerate(raw[brace_start:], start=brace_start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                raw = raw[brace_start:i + 1]
                break

    # Strategy 3: Fix common issues
    raw = re.sub(r",\s*([}\]])", r"\1", raw)  # Trailing commas
    raw = raw.replace("'", '"')  # Single quotes → double quotes

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


# ──────────────────────────────────────────────────────────────
# Content validation — detect garbage LLM responses
# ──────────────────────────────────────────────────────────────

def is_garbage_response(result: dict) -> bool:
    """
    Detect if the LLM returned a garbage/empty response that should be retried.

    A response is considered garbage if ALL of these are true:
      - match_percentage is 0
      - confidence_score is 0
      - no matched_skills
      - no reasoning
    """
    return (
        result.get("match_percentage", 0) == 0
        and result.get("confidence_score", 0) == 0
        and len(result.get("matched_skills", [])) == 0
        and not result.get("reasoning", "").strip()
    )


# ──────────────────────────────────────────────────────────────
# Main retry wrapper with all production features
# ──────────────────────────────────────────────────────────────

def call_with_retry(
    invoke_fn: Callable[[], Any],
    parse_fn: Callable[[Any], dict],
    settings: Optional[Settings] = None,
    circuit_breaker: Optional[CircuitBreaker] = None,
    validate_content: bool = True,
) -> tuple[dict, RetryTelemetry]:
    """
    Call an LLM function with production retry logic.

    Features:
      - Exponential backoff with jitter (prevents thundering herd)
      - Circuit breaker integration
      - JSON repair on parse failure
      - Content validation retry (detects garbage responses)
      - Full telemetry

    Args:
        invoke_fn: Callable that makes the LLM API call and returns raw response.
        parse_fn: Callable that parses the raw response into a dict.
        settings: App settings (defaults to global).
        circuit_breaker: Circuit breaker instance (defaults to global).
        validate_content: If True, retry on garbage responses.

    Returns:
        Tuple of (parsed_result_dict, RetryTelemetry).
    """
    settings = settings or get_settings()
    cb = circuit_breaker or get_circuit_breaker(settings)
    telemetry = RetryTelemetry()
    pipeline_start = time.time()

    # ── Circuit breaker check ──
    if not cb.allow_request():
        telemetry.circuit_breaker_tripped = True
        telemetry.used_fallback = True
        telemetry.total_latency_seconds = 0.0
        logger.warning("Circuit breaker OPEN — skipping LLM call")
        return {}, telemetry

    # ── Build tenacity retry decorator ──
    retry_decorator = retry(
        retry=retry_if_exception_type((RateLimitError, APITimeoutError, APIConnectionError)),
        stop=stop_after_attempt(settings.LLM_MAX_RETRIES),
        wait=wait_exponential_jitter(
            initial=settings.LLM_RETRY_DELAY,
            max=30,
            jitter=2,
        ),
        before_sleep=before_sleep_log(logger, log_level=30),  # WARNING
        reraise=True,
    )

    attempt = 0
    last_error: Optional[str] = None
    json_repair_attempted = False

    @retry_decorator
    def _invoke_with_retry():
        nonlocal attempt, last_error
        attempt += 1
        attempt_start = time.time()

        if attempt > 1:
            logger.warning(f"LLM retry attempt {attempt}/{settings.LLM_MAX_RETRIES}")

        try:
            response = invoke_fn()
            elapsed = time.time() - attempt_start
            telemetry.per_attempt_latency.append(round(elapsed, 3))
            logger.info(f"LLM responded in {elapsed:.2f}s (attempt {attempt})")
            return response
        except Exception as e:
            elapsed = time.time() - attempt_start
            telemetry.per_attempt_latency.append(round(elapsed, 3))
            last_error = f"{type(e).__name__}: {str(e)[:200]}"
            raise

    try:
        # ── Attempt LLM call ──
        response = _invoke_with_retry()
        telemetry.total_attempts = attempt
        telemetry.successful_attempt = attempt

        # ── Parse response ──
        try:
            result = parse_fn(response)
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            # ── JSON repair attempt ──
            json_repair_attempted = True
            telemetry.json_repair_attempted = True
            logger.warning(f"JSON parse failed, attempting repair: {e}")

            raw_content = ""
            if hasattr(response, "content"):
                raw_content = response.content or ""
            elif hasattr(response, "additional_kwargs"):
                fc = response.additional_kwargs.get("function_call", {})
                raw_content = fc.get("arguments", "")

            repaired = repair_json(raw_content)
            if repaired is not None:
                logger.info("JSON repair succeeded")
                result = repaired
            else:
                logger.error("JSON repair failed — using fallback")
                telemetry.used_fallback = True
                telemetry.last_error = f"JSON parse+repair failed: {e}"
                result = {}

        # ── Content validation retry ──
        if validate_content and is_garbage_response(result) and attempt < settings.LLM_MAX_RETRIES:
            logger.warning("Garbage response detected — retrying once")
            attempt += 1
            try:
                response2 = invoke_fn()
                result2 = parse_fn(response2)
                if not is_garbage_response(result2):
                    result = result2
                    telemetry.total_attempts = attempt
                    telemetry.successful_attempt = attempt
                    logger.info("Content validation retry succeeded")
            except Exception as e2:
                logger.warning(f"Content validation retry failed: {e2}")
                last_error = f"{type(e2).__name__}: {str(e2)[:200]}"

        cb.record_success()
        telemetry.last_error = last_error
        telemetry.total_latency_seconds = round(time.time() - pipeline_start, 3)
        return result, telemetry

    except RetryError as e:
        cb.record_failure(e)
        telemetry.total_attempts = attempt
        telemetry.successful_attempt = 0
        telemetry.used_fallback = True
        telemetry.last_error = f"All {attempt} attempts failed: {str(e)[:200]}"
        telemetry.total_latency_seconds = round(time.time() - pipeline_start, 3)
        logger.error(f"LLM failed after {attempt} attempts: {e}")
        return {}, telemetry

    except Exception as e:
        cb.record_failure(e)
        telemetry.total_attempts = attempt
        telemetry.successful_attempt = 0
        telemetry.used_fallback = True
        telemetry.last_error = f"{type(e).__name__}: {str(e)[:200]}"
        telemetry.total_latency_seconds = round(time.time() - pipeline_start, 3)
        logger.error(f"LLM call failed unexpectedly: {e}")
        return {}, telemetry


# Required for before_sleep_log
import logging as _logging  # noqa: E402

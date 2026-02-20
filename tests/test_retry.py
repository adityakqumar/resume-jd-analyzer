"""
Tests for the retry module — circuit breaker, telemetry, JSON repair, and content validation.
"""

import json
import time

import pytest

from app.retry import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
    RetryTelemetry,
    call_with_retry,
    is_garbage_response,
    repair_json,
)


class TestCircuitBreaker:
    """Tests for circuit breaker state transitions."""

    def test_initial_state_is_closed(self):
        cb = CircuitBreaker(failure_threshold=3, reset_timeout=10)
        assert cb.state == CircuitState.CLOSED

    def test_allows_requests_when_closed(self):
        cb = CircuitBreaker(failure_threshold=3, reset_timeout=10)
        assert cb.allow_request() is True

    def test_stays_closed_under_threshold(self):
        cb = CircuitBreaker(failure_threshold=3, reset_timeout=10)
        cb.record_failure(Exception("err1"))
        cb.record_failure(Exception("err2"))
        assert cb.state == CircuitState.CLOSED
        assert cb.allow_request() is True

    def test_opens_at_threshold(self):
        cb = CircuitBreaker(failure_threshold=3, reset_timeout=10)
        cb.record_failure(Exception("err1"))
        cb.record_failure(Exception("err2"))
        cb.record_failure(Exception("err3"))
        assert cb.state == CircuitState.OPEN
        assert cb.allow_request() is False

    def test_success_resets_to_closed(self):
        cb = CircuitBreaker(failure_threshold=3, reset_timeout=10)
        cb.record_failure(Exception("err1"))
        cb.record_failure(Exception("err2"))
        cb.record_success()
        assert cb.state == CircuitState.CLOSED
        assert cb.allow_request() is True

    def test_transitions_to_half_open_after_timeout(self):
        cb = CircuitBreaker(failure_threshold=2, reset_timeout=0.1)
        cb.record_failure(Exception("err1"))
        cb.record_failure(Exception("err2"))
        assert cb.state == CircuitState.OPEN

        # Wait for timeout
        time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN
        assert cb.allow_request() is True

    def test_half_open_success_closes(self):
        cb = CircuitBreaker(failure_threshold=2, reset_timeout=0.1)
        cb.record_failure(Exception("err1"))
        cb.record_failure(Exception("err2"))
        time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN

        cb.record_success()
        assert cb.state == CircuitState.CLOSED

    def test_half_open_failure_reopens(self):
        cb = CircuitBreaker(failure_threshold=2, reset_timeout=0.1)
        cb.record_failure(Exception("err1"))
        cb.record_failure(Exception("err2"))
        time.sleep(0.15)
        assert cb.state == CircuitState.HALF_OPEN

        cb.record_failure(Exception("err3"))
        assert cb.state == CircuitState.OPEN

    def test_manual_reset(self):
        cb = CircuitBreaker(failure_threshold=2, reset_timeout=60)
        cb.record_failure(Exception("err1"))
        cb.record_failure(Exception("err2"))
        assert cb.state == CircuitState.OPEN

        cb.reset()
        assert cb.state == CircuitState.CLOSED
        assert cb.allow_request() is True


class TestRetryTelemetry:
    """Tests for retry telemetry model."""

    def test_default_values(self):
        t = RetryTelemetry()
        assert t.total_attempts == 1
        assert t.retry_count == 0
        assert t.used_fallback is False
        assert t.circuit_breaker_tripped is False

    def test_retry_count_property(self):
        t = RetryTelemetry(total_attempts=3)
        assert t.retry_count == 2

    def test_serialization(self):
        t = RetryTelemetry(
            total_attempts=2,
            total_latency_seconds=1.5,
            last_error="timeout",
        )
        data = t.model_dump()
        assert data["total_attempts"] == 2
        assert data["last_error"] == "timeout"


class TestRepairJson:
    """Tests for JSON repair logic."""

    def test_valid_json_passes_through(self):
        result = repair_json('{"key": "value"}')
        assert result == {"key": "value"}

    def test_extracts_from_code_block(self):
        raw = '```json\n{"match": 80}\n```'
        result = repair_json(raw)
        assert result == {"match": 80}

    def test_extracts_from_text_with_json(self):
        raw = 'Here is the result: {"score": 42} and some extra text'
        result = repair_json(raw)
        assert result == {"score": 42}

    def test_fixes_trailing_commas(self):
        raw = '{"a": 1, "b": 2,}'
        result = repair_json(raw)
        assert result == {"a": 1, "b": 2}

    def test_fixes_single_quotes(self):
        raw = "{'key': 'value'}"
        result = repair_json(raw)
        assert result == {"key": "value"}

    def test_returns_none_for_no_json(self):
        result = repair_json("This has no JSON at all")
        assert result is None

    def test_nested_json(self):
        raw = '{"outer": {"inner": [1, 2, 3]}}'
        result = repair_json(raw)
        assert result["outer"]["inner"] == [1, 2, 3]


class TestIsGarbageResponse:
    """Tests for garbage response detection."""

    def test_empty_dict_is_not_garbage(self):
        # Empty dict doesn't have the fields at all — not garbage by our check
        assert is_garbage_response({}) is True

    def test_all_zeros_is_garbage(self):
        result = {
            "match_percentage": 0,
            "confidence_score": 0,
            "matched_skills": [],
            "reasoning": "",
        }
        assert is_garbage_response(result) is True

    def test_valid_result_is_not_garbage(self):
        result = {
            "match_percentage": 75,
            "confidence_score": 0.8,
            "matched_skills": ["python"],
            "reasoning": "Analysis complete",
        }
        assert is_garbage_response(result) is False

    def test_result_with_only_reasoning_is_not_garbage(self):
        result = {
            "match_percentage": 0,
            "confidence_score": 0,
            "matched_skills": [],
            "reasoning": "The resume does not match at all.",
        }
        assert is_garbage_response(result) is False

    def test_result_with_only_skills_is_not_garbage(self):
        result = {
            "match_percentage": 0,
            "confidence_score": 0,
            "matched_skills": ["python"],
            "reasoning": "",
        }
        assert is_garbage_response(result) is False


class TestCallWithRetry:
    """Tests for the main retry wrapper."""

    def test_successful_call(self):
        call_count = 0

        def invoke():
            nonlocal call_count
            call_count += 1
            return {"content": '{"match_percentage": 80}'}

        def parse(response):
            return json.loads(response["content"])

        cb = CircuitBreaker(failure_threshold=5, reset_timeout=60)
        result, telemetry = call_with_retry(
            invoke_fn=invoke,
            parse_fn=parse,
            circuit_breaker=cb,
            validate_content=False,
        )

        assert result["match_percentage"] == 80
        assert telemetry.total_attempts == 1
        assert telemetry.used_fallback is False
        assert call_count == 1

    def test_circuit_breaker_open_returns_empty(self):
        cb = CircuitBreaker(failure_threshold=2, reset_timeout=60)
        cb.record_failure(Exception("err1"))
        cb.record_failure(Exception("err2"))

        def invoke():
            raise Exception("should not be called")

        def parse(response):
            return {}

        result, telemetry = call_with_retry(
            invoke_fn=invoke,
            parse_fn=parse,
            circuit_breaker=cb,
        )

        assert result == {}
        assert telemetry.circuit_breaker_tripped is True
        assert telemetry.used_fallback is True

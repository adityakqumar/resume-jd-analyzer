"""
Tests for the evaluator module — metric computation and edge cases.
"""

import math

import pytest

from app.evaluator import (
    AggregateEvaluationResult,
    PairEvaluationResult,
    RetrievalMetrics,
    SkillExtractionMetrics,
    _dcg,
    _ndcg_at_k,
    _compute_verdict,
    evaluate_skill_extraction,
)


class TestDCG:
    """Tests for Discounted Cumulative Gain computation."""

    def test_single_score(self):
        result = _dcg([1.0])
        assert result == pytest.approx(1.0, rel=1e-4)

    def test_multiple_scores(self):
        # DCG = 1.0/log2(2) + 0.5/log2(3) + 0.25/log2(4)
        result = _dcg([1.0, 0.5, 0.25])
        expected = 1.0 + 0.5 / math.log2(3) + 0.25 / math.log2(4)
        assert result == pytest.approx(expected, rel=1e-4)

    def test_empty_scores(self):
        result = _dcg([])
        assert result == 0.0


class TestNDCG:
    """Tests for NDCG@k computation."""

    def test_perfect_order(self):
        # Already sorted → NDCG = 1.0
        scores = [1.0, 0.9, 0.8, 0.7, 0.6]
        assert _ndcg_at_k(scores, k=5) == pytest.approx(1.0, rel=1e-4)

    def test_reverse_order(self):
        scores = [0.1, 0.2, 0.3, 0.4, 0.5]
        result = _ndcg_at_k(scores, k=5)
        assert 0.0 < result < 1.0  # Should be less than perfect

    def test_empty_scores(self):
        assert _ndcg_at_k([], k=5) == 0.0

    def test_k_limits_scores(self):
        scores = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        result_k3 = _ndcg_at_k(scores, k=3)
        result_k7 = _ndcg_at_k(scores, k=7)
        # Both should be valid
        assert 0.0 <= result_k3 <= 1.0
        assert 0.0 <= result_k7 <= 1.0

    def test_single_score(self):
        assert _ndcg_at_k([0.8], k=5) == pytest.approx(1.0, rel=1e-4)

    def test_all_same_scores(self):
        # All same → NDCG should be 1.0
        assert _ndcg_at_k([0.5, 0.5, 0.5], k=3) == pytest.approx(1.0, rel=1e-4)


class TestSkillExtractionEvaluation:
    """Tests for skill extraction evaluation."""

    def test_perfect_match(self):
        text = "Experience with Python, Django, and Docker"
        expected = {"python", "django", "docker"}
        result = evaluate_skill_extraction(text, expected)
        assert result.precision == pytest.approx(1.0, abs=0.2)
        assert result.recall == pytest.approx(1.0, abs=0.2)

    def test_no_match(self):
        text = "I enjoy hiking and reading books"
        expected = {"python", "django", "kubernetes"}
        result = evaluate_skill_extraction(text, expected)
        assert result.precision == 0.0 or result.recall == 0.0

    def test_empty_expected(self):
        text = "Experience with Python"
        result = evaluate_skill_extraction(text, set())
        # With no expected skills, precision is undefined (0/0)
        assert result.expected_count == 0

    def test_empty_text(self):
        result = evaluate_skill_extraction("", {"python", "django"})
        assert result.extracted_count == 0
        assert result.recall == 0.0


class TestComputeVerdict:
    """Tests for pass/fail verdict computation."""

    def test_all_above_thresholds_passes(self):
        agg = AggregateEvaluationResult(
            num_pairs=3,
            avg_skill_f1=0.5,
            avg_retrieval_similarity=0.4,
            avg_ndcg=0.7,
            avg_hit_rate=0.6,
        )
        passed, verdict = _compute_verdict(agg)
        assert passed is True
        assert "PASS" in verdict

    def test_low_f1_fails(self):
        agg = AggregateEvaluationResult(
            num_pairs=3,
            avg_skill_f1=0.1,
            avg_retrieval_similarity=0.4,
            avg_ndcg=0.7,
            avg_hit_rate=0.6,
        )
        passed, verdict = _compute_verdict(agg)
        assert passed is False
        assert "FAIL" in verdict
        assert "Skill F1" in verdict

    def test_low_ndcg_fails(self):
        agg = AggregateEvaluationResult(
            num_pairs=3,
            avg_skill_f1=0.5,
            avg_retrieval_similarity=0.4,
            avg_ndcg=0.2,
            avg_hit_rate=0.6,
        )
        passed, verdict = _compute_verdict(agg)
        assert passed is False
        assert "NDCG" in verdict

    def test_custom_thresholds(self):
        agg = AggregateEvaluationResult(
            num_pairs=1,
            avg_skill_f1=0.9,
            avg_retrieval_similarity=0.8,
            avg_ndcg=0.95,
        )
        thresholds = {
            "min_skill_f1": 0.95,  # Very strict
            "min_retrieval_similarity": 0.2,
            "min_ndcg": 0.5,
            "min_hit_rate": 0.4,
        }
        passed, verdict = _compute_verdict(agg, thresholds)
        assert passed is False

    def test_none_skill_f1_skipped(self):
        """If avg_skill_f1 is None, it should be skipped in verdict."""
        agg = AggregateEvaluationResult(
            num_pairs=1,
            avg_skill_f1=None,
            avg_retrieval_similarity=0.4,
            avg_ndcg=0.7,
        )
        passed, verdict = _compute_verdict(agg)
        assert passed is True


class TestAggregateModel:
    """Tests for the aggregate result model."""

    def test_default_values(self):
        agg = AggregateEvaluationResult()
        assert agg.num_pairs == 0
        assert agg.passed is False
        assert agg.verdict == ""

    def test_serialization(self):
        agg = AggregateEvaluationResult(
            num_pairs=2,
            avg_ndcg=0.75,
            total_eval_time_seconds=5.5,
            passed=True,
            verdict="PASS",
        )
        data = agg.model_dump()
        assert data["num_pairs"] == 2
        assert data["passed"] is True

    def test_with_per_pair(self):
        pair = PairEvaluationResult(
            pair_name="test",
            resume_file="resume.txt",
            jd_file="jd.txt",
            retrieval=RetrievalMetrics(avg_similarity=0.5, ndcg_at_k=0.8),
            eval_latency_seconds=1.2,
        )
        agg = AggregateEvaluationResult(
            num_pairs=1,
            per_pair=[pair],
        )
        assert len(agg.per_pair) == 1
        assert agg.per_pair[0].eval_latency_seconds == 1.2

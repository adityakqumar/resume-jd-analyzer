"""
Evaluation module — production-grade metrics for retrieval, skill extraction, and LLM quality.

Metrics:
  - Skill extraction: precision, recall, F1
  - Retrieval quality: average similarity, hit rate, NDCG@k
  - Latency tracking: per-pair evaluation timing
  - Cross-pair aggregation: macro-averaged scores
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.config import get_settings, logger
from app.embeddings import build_faiss_index, chunk_text, get_embedding_model, query_faiss
from app.skill_extractor import extract_skills


# ──────────────────────────────────────────────────────────────
# Structured evaluation results
# ──────────────────────────────────────────────────────────────

class SkillExtractionMetrics(BaseModel):
    """Precision/recall/F1 for skill extraction."""
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    true_positives: list[str] = Field(default_factory=list)
    false_positives: list[str] = Field(default_factory=list)
    false_negatives: list[str] = Field(default_factory=list)
    extracted_count: int = 0
    expected_count: int = 0


class RetrievalMetrics(BaseModel):
    """Retrieval quality metrics for a single resume-JD pair."""
    num_jd_requirements: int = 0
    num_resume_chunks: int = 0
    avg_similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    hit_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ndcg_at_k: float = Field(default=0.0, ge=0.0, le=1.0)
    per_requirement: list[dict] = Field(default_factory=list)


class PairEvaluationResult(BaseModel):
    """Evaluation result for a single resume-JD pair."""
    pair_name: str
    resume_file: str
    jd_file: str
    skill_extraction: Optional[SkillExtractionMetrics] = None
    retrieval: RetrievalMetrics
    eval_latency_seconds: float = Field(
        default=0.0, description="Wall-clock time to evaluate this pair"
    )


class AggregateEvaluationResult(BaseModel):
    """Aggregated evaluation results across all pairs."""
    num_pairs: int = 0
    avg_skill_precision: Optional[float] = None
    avg_skill_recall: Optional[float] = None
    avg_skill_f1: Optional[float] = None
    avg_retrieval_similarity: float = 0.0
    avg_ndcg: float = 0.0
    avg_hit_rate: Optional[float] = None
    total_eval_time_seconds: float = 0.0
    avg_pair_latency_seconds: float = 0.0
    per_pair: list[PairEvaluationResult] = Field(default_factory=list)

    # Pass/fail thresholds
    passed: bool = Field(default=False, description="Whether all metrics meet minimum thresholds")
    verdict: str = Field(default="", description="Summary verdict string")


# ──────────────────────────────────────────────────────────────
# Metric computation functions
# ──────────────────────────────────────────────────────────────

def _dcg(scores: list[float]) -> float:
    """Compute Discounted Cumulative Gain."""
    return sum(s / math.log2(i + 2) for i, s in enumerate(scores))


def _ndcg_at_k(retrieved_scores: list[float], k: int = 5) -> float:
    """
    Compute Normalized Discounted Cumulative Gain at position k.

    Args:
        retrieved_scores: Similarity scores of retrieved documents in retrieval order.
        k: Number of positions to consider.

    Returns:
        NDCG@k score between 0.0 and 1.0.
    """
    scores = retrieved_scores[:k]
    if not scores:
        return 0.0

    dcg = _dcg(scores)
    ideal_scores = sorted(scores, reverse=True)
    idcg = _dcg(ideal_scores)

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_skill_extraction(
    text: str,
    expected_skills: set[str],
) -> SkillExtractionMetrics:
    """
    Evaluate skill extraction precision and recall against ground truth.
    """
    extracted = extract_skills(text)
    expected_lower = {s.lower() for s in expected_skills}

    tp = extracted & expected_lower
    fp = extracted - expected_lower
    fn = expected_lower - extracted

    precision = len(tp) / len(tp | fp) if (tp | fp) else 0.0
    recall = len(tp) / len(tp | fn) if (tp | fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return SkillExtractionMetrics(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        true_positives=sorted(tp),
        false_positives=sorted(fp),
        false_negatives=sorted(fn),
        extracted_count=len(extracted),
        expected_count=len(expected_lower),
    )


def evaluate_retrieval(
    resume_text: str,
    jd_text: str,
    expected_matches: list[str] | None = None,
    k: int = 5,
) -> RetrievalMetrics:
    """
    Evaluate retrieval quality with similarity, hit rate, and NDCG@k.
    """
    settings = get_settings()
    embeddings = get_embedding_model(settings)
    resume_chunks = chunk_text(resume_text)
    jd_chunks = chunk_text(jd_text, chunk_size=200, chunk_overlap=20)

    if not resume_chunks or not jd_chunks:
        return RetrievalMetrics()

    index = build_faiss_index(resume_chunks, embeddings)

    per_requirement: list[dict] = []
    all_similarities: list[float] = []
    total_score = 0.0

    for jd_chunk in jd_chunks:
        retrieved = query_faiss(index, jd_chunk, k=k)
        scores = [max(0.0, min(1.0, 1.0 - s)) for _, s in retrieved]
        avg_sim = sum(scores) / len(scores) if scores else 0.0

        all_similarities.extend(scores)
        per_requirement.append({
            "query": jd_chunk[:120],
            "num_retrieved": len(retrieved),
            "avg_similarity": round(avg_sim, 4),
            "top_score": round(scores[0], 4) if scores else 0.0,
        })
        total_score += avg_sim

    avg_retrieval_score = total_score / len(jd_chunks) if jd_chunks else 0.0

    # NDCG@k across all queries
    ndcg = _ndcg_at_k(all_similarities, k=k)

    # Hit rate: fraction of expected matches found in retrieved text
    hit_rate = None
    if expected_matches:
        all_retrieved_text = ""
        for jd_chunk in jd_chunks:
            for text, _ in query_faiss(index, jd_chunk, k=k):
                all_retrieved_text += " " + text.lower()

        hits = sum(1 for em in expected_matches if em.lower() in all_retrieved_text)
        hit_rate = round(hits / len(expected_matches), 4) if expected_matches else 0.0

    return RetrievalMetrics(
        num_jd_requirements=len(jd_chunks),
        num_resume_chunks=len(resume_chunks),
        avg_similarity=round(avg_retrieval_score, 4),
        hit_rate=hit_rate,
        ndcg_at_k=round(ndcg, 4),
        per_requirement=per_requirement,
    )


# ──────────────────────────────────────────────────────────────
# Pass/fail thresholds
# ──────────────────────────────────────────────────────────────

DEFAULT_THRESHOLDS = {
    "min_skill_f1": 0.3,
    "min_retrieval_similarity": 0.2,
    "min_ndcg": 0.5,
    "min_hit_rate": 0.4,
}


def _compute_verdict(aggregate: AggregateEvaluationResult, thresholds: dict | None = None) -> tuple[bool, str]:
    """Compute pass/fail verdict from aggregate metrics."""
    t = thresholds or DEFAULT_THRESHOLDS
    issues = []

    if aggregate.avg_skill_f1 is not None and aggregate.avg_skill_f1 < t["min_skill_f1"]:
        issues.append(f"Skill F1 ({aggregate.avg_skill_f1:.3f}) < {t['min_skill_f1']}")

    if aggregate.avg_retrieval_similarity < t["min_retrieval_similarity"]:
        issues.append(f"Retrieval similarity ({aggregate.avg_retrieval_similarity:.3f}) < {t['min_retrieval_similarity']}")

    if aggregate.avg_ndcg < t["min_ndcg"]:
        issues.append(f"NDCG ({aggregate.avg_ndcg:.3f}) < {t['min_ndcg']}")

    if aggregate.avg_hit_rate is not None and aggregate.avg_hit_rate < t["min_hit_rate"]:
        issues.append(f"Hit rate ({aggregate.avg_hit_rate:.3f}) < {t['min_hit_rate']}")

    if issues:
        return False, "FAIL: " + "; ".join(issues)
    return True, "PASS: All metrics above thresholds"


# ──────────────────────────────────────────────────────────────
# Main evaluation runner
# ──────────────────────────────────────────────────────────────

def run_evaluation(
    data_dir: str = "data",
    verbose: bool = False,
    thresholds: dict | None = None,
) -> AggregateEvaluationResult:
    """
    Run evaluation across all sample resume-JD pairs.

    Returns an AggregateEvaluationResult with per-pair and macro-averaged metrics,
    latency tracking, and pass/fail verdict.
    """
    eval_start = time.time()
    data_path = Path(data_dir)
    resumes_dir = data_path / "sample_resumes"
    jds_dir = data_path / "sample_jds"

    # Load ground truth
    gt_path = data_path / "ground_truth.json"
    ground_truth: dict = {}
    if gt_path.exists():
        try:
            with open(gt_path) as f:
                ground_truth = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse ground_truth.json: {e}")

    resume_files = sorted(resumes_dir.glob("*.txt")) if resumes_dir.exists() else []
    jd_files = sorted(jds_dir.glob("*.txt")) if jds_dir.exists() else []
    pairs = list(zip(resume_files, jd_files))

    if not pairs:
        logger.warning("No sample data found for evaluation.")
        return AggregateEvaluationResult()

    logger.info(f"Running evaluation on {len(pairs)} resume-JD pairs…")

    pair_results: list[PairEvaluationResult] = []
    skill_precisions: list[float] = []
    skill_recalls: list[float] = []
    skill_f1s: list[float] = []
    retrieval_sims: list[float] = []
    ndcg_scores: list[float] = []
    hit_rates: list[float] = []

    for resume_file, jd_file in pairs:
        pair_start = time.time()
        pair_name = resume_file.stem
        resume_text = resume_file.read_text()
        jd_text = jd_file.read_text()

        if verbose:
            logger.info(f"Evaluating pair: {pair_name}")

        # Skill extraction
        gt_skills = set(ground_truth.get(pair_name, {}).get("skills", []))
        skill_eval = None
        if gt_skills:
            skill_eval = evaluate_skill_extraction(resume_text, gt_skills)
            skill_precisions.append(skill_eval.precision)
            skill_recalls.append(skill_eval.recall)
            skill_f1s.append(skill_eval.f1)

        # Retrieval
        expected_matches = ground_truth.get(pair_name, {}).get("expected_matches", None)
        retrieval_eval = evaluate_retrieval(resume_text, jd_text, expected_matches)
        retrieval_sims.append(retrieval_eval.avg_similarity)
        ndcg_scores.append(retrieval_eval.ndcg_at_k)
        if retrieval_eval.hit_rate is not None:
            hit_rates.append(retrieval_eval.hit_rate)

        pair_elapsed = time.time() - pair_start

        pair_results.append(PairEvaluationResult(
            pair_name=pair_name,
            resume_file=str(resume_file),
            jd_file=str(jd_file),
            skill_extraction=skill_eval,
            retrieval=retrieval_eval,
            eval_latency_seconds=round(pair_elapsed, 3),
        ))

    total_time = time.time() - eval_start

    # Macro-average aggregation
    aggregate = AggregateEvaluationResult(
        num_pairs=len(pair_results),
        avg_skill_precision=round(sum(skill_precisions) / len(skill_precisions), 4) if skill_precisions else None,
        avg_skill_recall=round(sum(skill_recalls) / len(skill_recalls), 4) if skill_recalls else None,
        avg_skill_f1=round(sum(skill_f1s) / len(skill_f1s), 4) if skill_f1s else None,
        avg_retrieval_similarity=round(sum(retrieval_sims) / len(retrieval_sims), 4) if retrieval_sims else 0.0,
        avg_ndcg=round(sum(ndcg_scores) / len(ndcg_scores), 4) if ndcg_scores else 0.0,
        avg_hit_rate=round(sum(hit_rates) / len(hit_rates), 4) if hit_rates else None,
        total_eval_time_seconds=round(total_time, 3),
        avg_pair_latency_seconds=round(total_time / len(pair_results), 3) if pair_results else 0.0,
        per_pair=pair_results,
    )

    # Compute verdict
    passed, verdict = _compute_verdict(aggregate, thresholds)
    aggregate.passed = passed
    aggregate.verdict = verdict

    logger.info(
        f"Evaluation complete: {len(pair_results)} pairs in {total_time:.2f}s. "
        f"Avg F1={aggregate.avg_skill_f1}, Avg NDCG={aggregate.avg_ndcg:.4f}. "
        f"Verdict: {verdict}"
    )
    return aggregate

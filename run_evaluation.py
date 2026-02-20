#!/usr/bin/env python3
"""
Evaluation CLI — run retrieval and skill extraction metrics on sample data.

Usage:
    python run_evaluation.py
    python run_evaluation.py --data-dir data --verbose --output data/evaluation_results.json
    python run_evaluation.py --format markdown
    python run_evaluation.py --format json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from app.evaluator import run_evaluation


def _format_table_row(cols: list[str], widths: list[int]) -> str:
    """Format a row for a fixed-width ASCII table."""
    return "│ " + " │ ".join(c.ljust(w) for c, w in zip(cols, widths)) + " │"


def _format_separator(widths: list[int], style: str = "middle") -> str:
    """Format a separator line for an ASCII table."""
    chars = {"top": ("┌", "┬", "┐"), "middle": ("├", "┼", "┤"), "bottom": ("└", "┴", "┘")}
    left, mid, right = chars[style]
    return left + mid.join("─" * (w + 2) for w in widths) + right


def print_results_table(aggregate, verbose: bool = False) -> None:
    """Print evaluation results as formatted ASCII tables."""
    print("\n" + "=" * 70)
    print("  📊 RESUME + JD ANALYZER — EVALUATION REPORT")
    print("=" * 70)

    # ── Aggregate Summary ──
    print("\n┌─────────────────────────────────────────────┐")
    print("│          AGGREGATE METRICS (macro-avg)      │")
    print("├─────────────────────────────────────────────┤")
    print(f"│  Pairs evaluated:      {aggregate.num_pairs:<20} │")
    if aggregate.avg_skill_precision is not None:
        print(f"│  Skill Precision:      {aggregate.avg_skill_precision:<20.4f} │")
        print(f"│  Skill Recall:         {aggregate.avg_skill_recall:<20.4f} │")
        print(f"│  Skill F1:             {aggregate.avg_skill_f1:<20.4f} │")
    print(f"│  Retrieval Similarity: {aggregate.avg_retrieval_similarity:<20.4f} │")
    print(f"│  NDCG@5:               {aggregate.avg_ndcg:<20.4f} │")
    if aggregate.avg_hit_rate is not None:
        print(f"│  Hit Rate:             {aggregate.avg_hit_rate:<20.4f} │")
    print(f"│  Total Eval Time:      {aggregate.total_eval_time_seconds:<20.3f} │")
    print(f"│  Avg Pair Latency:     {aggregate.avg_pair_latency_seconds:<20.3f} │")
    print("├─────────────────────────────────────────────┤")

    # Verdict
    icon = "✅" if aggregate.passed else "❌"
    print(f"│  {icon} {aggregate.verdict:<41} │")
    print("└─────────────────────────────────────────────┘")

    # ── Per-Pair Table ──
    print("\n  PER-PAIR RESULTS")
    headers = ["Pair", "Precision", "Recall", "F1", "Similarity", "NDCG@5", "Hit Rate", "Latency"]
    widths = [12, 10, 10, 10, 10, 10, 10, 10]

    print(f"  {_format_separator(widths, 'top')}")
    print(f"  {_format_table_row(headers, widths)}")
    print(f"  {_format_separator(widths, 'middle')}")

    for pr in aggregate.per_pair:
        se = pr.skill_extraction
        rt = pr.retrieval
        row = [
            pr.pair_name[:12],
            f"{se.precision:.4f}" if se else "N/A",
            f"{se.recall:.4f}" if se else "N/A",
            f"{se.f1:.4f}" if se else "N/A",
            f"{rt.avg_similarity:.4f}",
            f"{rt.ndcg_at_k:.4f}",
            f"{rt.hit_rate:.4f}" if rt.hit_rate is not None else "N/A",
            f"{pr.eval_latency_seconds:.3f}s",
        ]
        print(f"  {_format_table_row(row, widths)}")

    print(f"  {_format_separator(widths, 'bottom')}")

    # ── Verbose: Per-pair detail ──
    if verbose:
        for pr in aggregate.per_pair:
            print(f"\n  ── {pr.pair_name} ──")
            if pr.skill_extraction:
                se = pr.skill_extraction
                if se.false_positives:
                    print(f"    False positives: {', '.join(se.false_positives[:10])}")
                if se.false_negatives:
                    print(f"    False negatives: {', '.join(se.false_negatives[:10])}")
            print(f"    Resume chunks: {pr.retrieval.num_resume_chunks}")
            print(f"    JD requirements: {pr.retrieval.num_jd_requirements}")
            print(f"    Eval latency: {pr.eval_latency_seconds:.3f}s")

    print()


def print_results_markdown(aggregate) -> None:
    """Print evaluation results as Markdown."""
    print("# 📊 Evaluation Report\n")

    print("## Aggregate Metrics\n")
    print(f"| Metric | Value |")
    print(f"|--------|-------|")
    print(f"| Pairs evaluated | {aggregate.num_pairs} |")
    if aggregate.avg_skill_precision is not None:
        print(f"| Skill Precision | {aggregate.avg_skill_precision:.4f} |")
        print(f"| Skill Recall | {aggregate.avg_skill_recall:.4f} |")
        print(f"| Skill F1 | {aggregate.avg_skill_f1:.4f} |")
    print(f"| Retrieval Similarity | {aggregate.avg_retrieval_similarity:.4f} |")
    print(f"| NDCG@5 | {aggregate.avg_ndcg:.4f} |")
    if aggregate.avg_hit_rate is not None:
        print(f"| Hit Rate | {aggregate.avg_hit_rate:.4f} |")
    print(f"| Total Eval Time | {aggregate.total_eval_time_seconds:.3f}s |")
    print(f"| Avg Pair Latency | {aggregate.avg_pair_latency_seconds:.3f}s |")
    print()

    icon = "✅" if aggregate.passed else "❌"
    print(f"> {icon} **{aggregate.verdict}**\n")

    print("## Per-Pair Results\n")
    print("| Pair | Precision | Recall | F1 | Similarity | NDCG@5 | Hit Rate | Latency |")
    print("|------|-----------|--------|-----|------------|--------|----------|---------|")
    for pr in aggregate.per_pair:
        se = pr.skill_extraction
        rt = pr.retrieval
        p = f"{se.precision:.4f}" if se else "N/A"
        r = f"{se.recall:.4f}" if se else "N/A"
        f1 = f"{se.f1:.4f}" if se else "N/A"
        hr = f"{rt.hit_rate:.4f}" if rt.hit_rate is not None else "N/A"
        print(f"| {pr.pair_name} | {p} | {r} | {f1} | {rt.avg_similarity:.4f} | {rt.ndcg_at_k:.4f} | {hr} | {pr.eval_latency_seconds:.3f}s |")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Run evaluation metrics on sample resume-JD pairs",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Path to data directory (default: data)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Export results as JSON to this path",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed per-pair information",
    )
    parser.add_argument(
        "--format", "-f",
        choices=["table", "json", "markdown"],
        default="table",
        help="Output format (default: table)",
    )
    args = parser.parse_args()

    print("🔄 Running evaluation…")
    aggregate = run_evaluation(data_dir=args.data_dir, verbose=args.verbose)

    if aggregate.num_pairs == 0:
        print("❌ No sample data found. Add files to data/sample_resumes/ and data/sample_jds/")
        sys.exit(1)

    # Display results
    if args.format == "json":
        print(json.dumps(aggregate.model_dump(), indent=2))
    elif args.format == "markdown":
        print_results_markdown(aggregate)
    else:
        print_results_table(aggregate, verbose=args.verbose)

    # Export JSON
    output_path = args.output or str(Path(args.data_dir) / "evaluation_results.json")
    with open(output_path, "w") as f:
        json.dump(aggregate.model_dump(), f, indent=2)
    print(f"📁 Results exported to {output_path}")

    # Exit code based on verdict
    if not aggregate.passed:
        sys.exit(2)


if __name__ == "__main__":
    main()

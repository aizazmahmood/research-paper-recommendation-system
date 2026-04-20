#!/usr/bin/env python3
"""Run the non-personalised popularity baseline on the frozen temporal split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.baselines import (
    build_preprocessed_work_index,
    evaluate_popularity_baseline,
    load_csv_records,
    render_popularity_report,
    write_instance_metrics_csv,
)
from recommender_system.config import get_settings
from recommender_system.corpus_policy import (
    DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX,
    DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX,
    DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX,
)
from recommender_system.logging_utils import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the non-personalised popularity baseline on the frozen temporal evaluation dataset."
    )
    parser.add_argument("--preprocessed-path", type=Path, default=None)
    parser.add_argument("--temporal-instances-path", type=Path, default=None)
    parser.add_argument("--temporal-summary-path", type=Path, default=None)
    parser.add_argument("--corpus-metadata-path", type=Path, default=None)
    parser.add_argument("--output-prefix", default=DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("run_popularity_baseline")
    settings = get_settings()

    preprocessed_path = args.preprocessed_path or (
        settings.processed_data_dir / f"{DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX}_preprocessed.csv"
    )
    temporal_instances_path = args.temporal_instances_path or (
        settings.repo_root / "results" / "tables" / f"{DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX}_instances.csv"
    )
    temporal_summary_path = args.temporal_summary_path or (
        settings.repo_root / "results" / "tables" / f"{DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX}_summary.json"
    )
    corpus_metadata_path = args.corpus_metadata_path or (
        settings.interim_data_dir / f"{DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX}_metadata.json"
    )

    for path in [preprocessed_path, temporal_instances_path, temporal_summary_path, corpus_metadata_path]:
        if not path.exists():
            logger.error("Required input file not found: %s", path)
            return 1

    temporal_summary = json.loads(temporal_summary_path.read_text(encoding="utf-8"))
    if not temporal_summary.get("surviving_instances_have_no_temporal_leakage", False):
        logger.error("Frozen temporal dataset still reports temporal validity warnings: %s", temporal_summary_path)
        return 1

    preprocessed_records = load_csv_records(preprocessed_path)
    temporal_instances = load_csv_records(temporal_instances_path)
    work_index = build_preprocessed_work_index(preprocessed_records)
    metric_rows, baseline_summary = evaluate_popularity_baseline(temporal_instances, work_index)

    corpus_metadata = json.loads(corpus_metadata_path.read_text(encoding="utf-8"))
    baseline_summary.update(
        {
            "output_prefix": args.output_prefix,
            "temporal_instances_path": str(temporal_instances_path),
            "temporal_summary_path": str(temporal_summary_path),
            "preprocessed_path": str(preprocessed_path),
            "corpus_metadata_path": str(corpus_metadata_path),
            "corpus_sort": corpus_metadata.get("sort"),
            "dataset_size_used": temporal_summary.get("total_valid_split_instances", 0),
            "train_profile_size_stats": temporal_summary.get("train_profile_size_stats", {}),
            "valid_relevance_count_stats": temporal_summary.get("valid_relevance_count_stats", {}),
            "candidate_count_stats": temporal_summary.get("candidate_count_stats", {}),
            "popularity_score_definition": "global cited_by_count descending within each frozen candidate pool",
            "candidate_pool_definition": (
                "works in the corpus published on or before the held-out timestamp, "
                "excluding the held-out work and the user's training history"
            ),
        }
    )

    results_dir = settings.repo_root / "results" / "tables"
    instance_metrics_path = results_dir / f"{args.output_prefix}_instance_metrics.csv"
    summary_json_path = results_dir / f"{args.output_prefix}_summary.json"
    report_path = results_dir / f"{args.output_prefix}_report.md"

    write_instance_metrics_csv(metric_rows, instance_metrics_path)
    summary_json_path.write_text(json.dumps(baseline_summary, indent=2), encoding="utf-8")
    report_path.write_text(
        render_popularity_report(baseline_summary, title=f"{args.output_prefix} Report"),
        encoding="utf-8",
    )

    print("Popularity baseline run succeeded.")
    print(f"Frozen instances used: {baseline_summary['dataset_size_used']}")
    print(f"Precision@5: {baseline_summary['aggregate_metrics']['precision_at_5']}")
    print(f"Precision@10: {baseline_summary['aggregate_metrics']['precision_at_10']}")
    print(f"Recall@5: {baseline_summary['aggregate_metrics']['recall_at_5']}")
    print(f"Recall@10: {baseline_summary['aggregate_metrics']['recall_at_10']}")
    print(f"nDCG@5: {baseline_summary['aggregate_metrics']['ndcg_at_5']}")
    print(f"nDCG@10: {baseline_summary['aggregate_metrics']['ndcg_at_10']}")
    print(f"MRR: {baseline_summary['aggregate_metrics']['mrr']}")
    print(f"Instance metrics saved to: {instance_metrics_path}")
    print(f"Summary JSON saved to: {summary_json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

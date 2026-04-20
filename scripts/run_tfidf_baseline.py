#!/usr/bin/env python3
"""Run the TF-IDF personalised baseline on the frozen temporal split."""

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
    render_model_comparison_report,
    rank_candidate_ids_by_popularity,
    write_instance_metrics_csv,
    write_model_comparison_csv,
)
from recommender_system.config import get_settings
from recommender_system.corpus_policy import (
    DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX,
    DEFAULT_MODEL_COMPARISON_OUTPUT_PREFIX,
    DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX,
    DEFAULT_QUALITATIVE_INSPECTION_COUNT,
    DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX,
    DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX,
)
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.text_baselines import evaluate_tfidf_baseline, render_tfidf_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the TF-IDF personalised baseline on the frozen temporal evaluation dataset."
    )
    parser.add_argument("--preprocessed-path", type=Path, default=None)
    parser.add_argument("--temporal-instances-path", type=Path, default=None)
    parser.add_argument("--temporal-summary-path", type=Path, default=None)
    parser.add_argument("--corpus-metadata-path", type=Path, default=None)
    parser.add_argument("--output-prefix", default=DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX)
    parser.add_argument("--comparison-prefix", default=DEFAULT_MODEL_COMPARISON_OUTPUT_PREFIX)
    parser.add_argument("--qualitative-count", type=int, default=DEFAULT_QUALITATIVE_INSPECTION_COUNT)
    return parser.parse_args()


def _build_comparison_rows(tfidf_summary: dict[str, object], popularity_summary: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for model_name, summary in [
        ("popularity", popularity_summary),
        ("tfidf", tfidf_summary),
    ]:
        metrics = summary["aggregate_metrics"]
        rows.append(
            {
                "model_name": model_name,
                "valid_instance_count": summary["dataset_size_used"],
                "precision_at_5": metrics["precision_at_5"],
                "precision_at_10": metrics["precision_at_10"],
                "recall_at_5": metrics["recall_at_5"],
                "recall_at_10": metrics["recall_at_10"],
                "ndcg_at_5": metrics["ndcg_at_5"],
                "ndcg_at_10": metrics["ndcg_at_10"],
                "mrr": metrics["mrr"],
            }
        )
    return rows


def _render_qualitative_report(
    temporal_instances: list[dict[str, str]],
    tfidf_rows: list[dict[str, object]],
    popularity_rows: list[dict[str, object]],
    work_index: dict[str, dict[str, object]],
    *,
    sample_size: int,
    title: str,
) -> str:
    tfidf_lookup = {
        (row["proxy_user_id"], row["heldout_work_id"]): json.loads(row["top_10_recommendation_ids"])
        for row in tfidf_rows
    }
    popularity_lookup = {
        (row["proxy_user_id"], row["heldout_work_id"]): json.loads(row["top_10_recommendation_ids"])
        for row in popularity_rows
    }

    lines = [f"# {title}", ""]
    for instance in temporal_instances[:sample_size]:
        key = (instance["proxy_user_id"], instance["heldout_work_id"])
        heldout_title = work_index.get(instance["heldout_work_id"], {}).get("title_final") or instance["heldout_work_id"]
        relevant_ids = set(json.loads(instance["valid_relevant_work_ids"]))

        lines.append(f"## Proxy User {instance['proxy_user_id']}")
        lines.append("")
        lines.append(f"- Held-out paper: {heldout_title}")
        lines.append(f"- Held-out work id: {instance['heldout_work_id']}")
        lines.append("- Relevant items:")
        for relevant_work_id in sorted(relevant_ids):
            relevant_title = work_index.get(relevant_work_id, {}).get("title_final") or relevant_work_id
            lines.append(f"  - {relevant_title}")
        lines.append("")
        lines.append("### TF-IDF Top 10")
        lines.append("")
        for rank_index, work_id in enumerate(tfidf_lookup.get(key, [])[:10], start=1):
            title_value = work_index.get(work_id, {}).get("title_final") or work_id
            relevant_marker = " [relevant]" if work_id in relevant_ids else ""
            lines.append(f"- {rank_index}. {title_value}{relevant_marker}")
        lines.append("")
        lines.append("### Popularity Top 10")
        lines.append("")
        for rank_index, work_id in enumerate(popularity_lookup.get(key, [])[:10], start=1):
            title_value = work_index.get(work_id, {}).get("title_final") or work_id
            relevant_marker = " [relevant]" if work_id in relevant_ids else ""
            lines.append(f"- {rank_index}. {title_value}{relevant_marker}")
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("run_tfidf_baseline")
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
    corpus_metadata = json.loads(corpus_metadata_path.read_text(encoding="utf-8"))

    popularity_rows, popularity_summary = evaluate_popularity_baseline(temporal_instances, work_index)
    tfidf_rows, tfidf_summary = evaluate_tfidf_baseline(temporal_instances, work_index)

    shared_summary_fields = {
        "dataset_size_used": temporal_summary.get("total_valid_split_instances", 0),
        "candidate_count_stats": temporal_summary.get("candidate_count_stats", {}),
        "train_profile_size_stats": temporal_summary.get("train_profile_size_stats", {}),
        "valid_relevance_count_stats": temporal_summary.get("valid_relevance_count_stats", {}),
        "corpus_sort": corpus_metadata.get("sort"),
        "temporal_instances_path": str(temporal_instances_path),
        "temporal_summary_path": str(temporal_summary_path),
        "preprocessed_path": str(preprocessed_path),
        "corpus_metadata_path": str(corpus_metadata_path),
    }
    popularity_summary.update(
        {
            **shared_summary_fields,
            "output_prefix": DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX,
            "popularity_score_definition": "global cited_by_count descending within each frozen candidate pool",
        }
    )
    tfidf_summary.update(
        {
            **shared_summary_fields,
            "output_prefix": args.output_prefix,
            "candidate_pool_definition": (
                "frozen candidate_work_ids from the temporal evaluation dataset"
            ),
            "leakage_precaution": (
                "TF-IDF fitting uses only documents available up to each instance cutoff and excludes the held-out work from fitting"
            ),
        }
    )

    comparison_rows = _build_comparison_rows(tfidf_summary, popularity_summary)

    results_dir = settings.repo_root / "results" / "tables"
    tfidf_instance_metrics_path = results_dir / f"{args.output_prefix}_instance_metrics.csv"
    tfidf_summary_path = results_dir / f"{args.output_prefix}_summary.json"
    tfidf_report_path = results_dir / f"{args.output_prefix}_report.md"
    comparison_csv_path = results_dir / f"{args.comparison_prefix}.csv"
    comparison_md_path = results_dir / f"{args.comparison_prefix}.md"
    qualitative_report_path = results_dir / f"{args.output_prefix}_qualitative_examples.md"

    write_instance_metrics_csv(tfidf_rows, tfidf_instance_metrics_path)
    tfidf_summary_path.write_text(json.dumps(tfidf_summary, indent=2), encoding="utf-8")
    tfidf_report_path.write_text(
        render_tfidf_report(tfidf_summary, title=f"{args.output_prefix} Report"),
        encoding="utf-8",
    )
    write_model_comparison_csv(comparison_rows, comparison_csv_path)
    comparison_md_path.write_text(
        render_model_comparison_report(comparison_rows, title=f"{args.comparison_prefix} Report"),
        encoding="utf-8",
    )
    qualitative_report_path.write_text(
        _render_qualitative_report(
            temporal_instances,
            tfidf_rows,
            popularity_rows,
            work_index,
            sample_size=args.qualitative_count,
            title=f"{args.output_prefix} Qualitative Examples",
        ),
        encoding="utf-8",
    )

    print("TF-IDF baseline run succeeded.")
    print(f"Frozen instances used: {tfidf_summary['dataset_size_used']}")
    print(f"Unique cutoff dates processed: {tfidf_summary['unique_cutoff_dates']}")
    print(f"Precision@5: {tfidf_summary['aggregate_metrics']['precision_at_5']}")
    print(f"Precision@10: {tfidf_summary['aggregate_metrics']['precision_at_10']}")
    print(f"Recall@5: {tfidf_summary['aggregate_metrics']['recall_at_5']}")
    print(f"Recall@10: {tfidf_summary['aggregate_metrics']['recall_at_10']}")
    print(f"nDCG@5: {tfidf_summary['aggregate_metrics']['ndcg_at_5']}")
    print(f"nDCG@10: {tfidf_summary['aggregate_metrics']['ndcg_at_10']}")
    print(f"MRR: {tfidf_summary['aggregate_metrics']['mrr']}")
    print(f"TF-IDF metrics saved to: {tfidf_instance_metrics_path}")
    print(f"Comparison CSV saved to: {comparison_csv_path}")
    print(f"Qualitative report saved to: {qualitative_report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

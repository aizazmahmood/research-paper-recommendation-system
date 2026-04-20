#!/usr/bin/env python3
"""Run the dense semantic baseline on the frozen temporal split."""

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
    load_csv_records,
    render_model_comparison_report,
    write_instance_metrics_csv,
    write_model_comparison_csv,
)
from recommender_system.config import get_settings
from recommender_system.corpus_policy import (
    DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX,
    DEFAULT_DENSE_MODEL_NAME,
    DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX,
    DEFAULT_MODEL_COMPARISON_V2_OUTPUT_PREFIX,
    DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX,
    DEFAULT_QUALITATIVE_INSPECTION_COUNT,
    DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX,
    DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX,
)
from recommender_system.dense_baselines import (
    DenseBaselineDependencyError,
    DenseConfig,
    compute_corpus_embeddings,
    evaluate_dense_baseline_from_embeddings,
    render_dense_report,
    save_embedding_artifacts,
)
from recommender_system.logging_utils import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the dense semantic baseline on the frozen temporal evaluation dataset."
    )
    parser.add_argument("--preprocessed-path", type=Path, default=None)
    parser.add_argument("--temporal-instances-path", type=Path, default=None)
    parser.add_argument("--temporal-summary-path", type=Path, default=None)
    parser.add_argument("--corpus-metadata-path", type=Path, default=None)
    parser.add_argument("--popularity-summary-path", type=Path, default=None)
    parser.add_argument("--popularity-instance-path", type=Path, default=None)
    parser.add_argument("--tfidf-summary-path", type=Path, default=None)
    parser.add_argument("--tfidf-instance-path", type=Path, default=None)
    parser.add_argument("--output-prefix", default=DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX)
    parser.add_argument("--comparison-prefix", default=DEFAULT_MODEL_COMPARISON_V2_OUTPUT_PREFIX)
    parser.add_argument("--model-name", default=DEFAULT_DENSE_MODEL_NAME)
    parser.add_argument("--qualitative-count", type=int, default=DEFAULT_QUALITATIVE_INSPECTION_COUNT)
    return parser.parse_args()


def _build_comparison_rows(*summaries: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for summary in summaries:
        metrics = summary["aggregate_metrics"]
        rows.append(
            {
                "model_name": summary["model_name"],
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


def _load_metric_lookup(instance_metric_path: Path) -> dict[tuple[str, str], list[str]]:
    rows = load_csv_records(instance_metric_path)
    return {
        (row["proxy_user_id"], row["heldout_work_id"]): json.loads(row["top_10_recommendation_ids"])
        for row in rows
    }


def _render_qualitative_report(
    temporal_instances: list[dict[str, str]],
    popularity_lookup: dict[tuple[str, str], list[str]],
    tfidf_lookup: dict[tuple[str, str], list[str]],
    dense_lookup: dict[tuple[str, str], list[str]],
    work_index: dict[str, dict[str, object]],
    *,
    sample_size: int,
    title: str,
) -> str:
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

        for label, lookup in [
            ("Popularity Top 10", popularity_lookup),
            ("TF-IDF Top 10", tfidf_lookup),
            ("Dense Top 10", dense_lookup),
        ]:
            lines.append(f"### {label}")
            lines.append("")
            for rank_index, work_id in enumerate(lookup.get(key, [])[:10], start=1):
                title_value = work_index.get(work_id, {}).get("title_final") or work_id
                relevant_marker = " [relevant]" if work_id in relevant_ids else ""
                lines.append(f"- {rank_index}. {title_value}{relevant_marker}")
            lines.append("")

    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("run_dense_baseline")
    settings = get_settings()

    results_dir = settings.repo_root / "results" / "tables"
    preprocessed_path = args.preprocessed_path or (
        settings.processed_data_dir / f"{DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX}_preprocessed.csv"
    )
    temporal_instances_path = args.temporal_instances_path or (
        results_dir / f"{DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX}_instances.csv"
    )
    temporal_summary_path = args.temporal_summary_path or (
        results_dir / f"{DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX}_summary.json"
    )
    corpus_metadata_path = args.corpus_metadata_path or (
        settings.interim_data_dir / f"{DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX}_metadata.json"
    )
    popularity_summary_path = args.popularity_summary_path or (
        results_dir / f"{DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX}_summary.json"
    )
    popularity_instance_path = args.popularity_instance_path or (
        results_dir / f"{DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX}_instance_metrics.csv"
    )
    tfidf_summary_path = args.tfidf_summary_path or (
        results_dir / f"{DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX}_summary.json"
    )
    tfidf_instance_path = args.tfidf_instance_path or (
        results_dir / f"{DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX}_instance_metrics.csv"
    )

    required_paths = [
        preprocessed_path,
        temporal_instances_path,
        temporal_summary_path,
        corpus_metadata_path,
        popularity_summary_path,
        popularity_instance_path,
        tfidf_summary_path,
        tfidf_instance_path,
    ]
    for path in required_paths:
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

    dense_config = DenseConfig(model_name=args.model_name)
    embedding_matrix_path = settings.processed_data_dir / f"{args.output_prefix}_embeddings.npy"
    embedding_metadata_path = settings.processed_data_dir / f"{args.output_prefix}_embedding_metadata.json"

    try:
        work_ids, embeddings, embedding_metadata = compute_corpus_embeddings(
            work_index,
            config=dense_config,
        )
    except DenseBaselineDependencyError as exc:
        logger.error("%s", exc)
        return 1

    save_embedding_artifacts(
        work_ids,
        embeddings,
        embedding_metadata,
        matrix_output_path=embedding_matrix_path,
        metadata_output_path=embedding_metadata_path,
    )
    dense_rows, dense_summary = evaluate_dense_baseline_from_embeddings(
        temporal_instances,
        work_ids,
        embeddings,
        model_name=args.model_name,
    )

    popularity_summary = json.loads(popularity_summary_path.read_text(encoding="utf-8"))
    tfidf_summary = json.loads(tfidf_summary_path.read_text(encoding="utf-8"))
    for summary, model_name in [
        (popularity_summary, "popularity"),
        (tfidf_summary, "tfidf"),
    ]:
        summary["model_name"] = model_name
        summary["dataset_size_used"] = summary.get("dataset_size_used", summary.get("evaluated_instances", 0))

    dense_summary.update(
        {
            "dataset_size_used": temporal_summary.get("total_valid_split_instances", 0),
            "candidate_count_stats": temporal_summary.get("candidate_count_stats", {}),
            "train_profile_size_stats": temporal_summary.get("train_profile_size_stats", {}),
            "valid_relevance_count_stats": temporal_summary.get("valid_relevance_count_stats", {}),
            "corpus_sort": corpus_metadata.get("sort"),
            "temporal_instances_path": str(temporal_instances_path),
            "temporal_summary_path": str(temporal_summary_path),
            "preprocessed_path": str(preprocessed_path),
            "corpus_metadata_path": str(corpus_metadata_path),
            "embedding_matrix_path": str(embedding_matrix_path),
            "embedding_metadata_path": str(embedding_metadata_path),
            "output_prefix": args.output_prefix,
            "candidate_pool_definition": "frozen candidate_work_ids from the temporal evaluation dataset",
            "leakage_precaution": (
                "Embeddings are precomputed once with a frozen pretrained encoder; temporal safety comes from the frozen split, "
                "the training-history centroid, and candidate-pool restriction."
            ),
        }
    )

    comparison_rows = _build_comparison_rows(popularity_summary, tfidf_summary, dense_summary)

    dense_instance_metrics_path = results_dir / f"{args.output_prefix}_instance_metrics.csv"
    dense_summary_path = results_dir / f"{args.output_prefix}_summary.json"
    dense_report_path = results_dir / f"{args.output_prefix}_report.md"
    comparison_csv_path = results_dir / f"{args.comparison_prefix}.csv"
    comparison_md_path = results_dir / f"{args.comparison_prefix}.md"
    qualitative_report_path = results_dir / f"{args.output_prefix}_qualitative_examples.md"

    write_instance_metrics_csv(dense_rows, dense_instance_metrics_path)
    dense_summary_path.write_text(json.dumps(dense_summary, indent=2), encoding="utf-8")
    dense_report_path.write_text(
        render_dense_report(dense_summary, title=f"{args.output_prefix} Report"),
        encoding="utf-8",
    )
    write_model_comparison_csv(comparison_rows, comparison_csv_path)
    comparison_md_path.write_text(
        render_model_comparison_report(comparison_rows, title=f"{args.comparison_prefix} Report"),
        encoding="utf-8",
    )

    popularity_lookup = _load_metric_lookup(popularity_instance_path)
    tfidf_lookup = _load_metric_lookup(tfidf_instance_path)
    dense_lookup = {
        (row["proxy_user_id"], row["heldout_work_id"]): json.loads(row["top_10_recommendation_ids"])
        for row in dense_rows
    }
    qualitative_report_path.write_text(
        _render_qualitative_report(
            temporal_instances,
            popularity_lookup,
            tfidf_lookup,
            dense_lookup,
            work_index,
            sample_size=args.qualitative_count,
            title=f"{args.output_prefix} Qualitative Examples",
        ),
        encoding="utf-8",
    )

    print("Dense baseline run succeeded.")
    print(f"Frozen instances used: {dense_summary['dataset_size_used']}")
    print(f"Dense model: {dense_summary['model_name']}")
    print(f"Precision@5: {dense_summary['aggregate_metrics']['precision_at_5']}")
    print(f"Precision@10: {dense_summary['aggregate_metrics']['precision_at_10']}")
    print(f"Recall@5: {dense_summary['aggregate_metrics']['recall_at_5']}")
    print(f"Recall@10: {dense_summary['aggregate_metrics']['recall_at_10']}")
    print(f"nDCG@5: {dense_summary['aggregate_metrics']['ndcg_at_5']}")
    print(f"nDCG@10: {dense_summary['aggregate_metrics']['ndcg_at_10']}")
    print(f"MRR: {dense_summary['aggregate_metrics']['mrr']}")
    print(f"Embedding metadata saved to: {embedding_metadata_path}")
    print(f"Dense metrics saved to: {dense_instance_metrics_path}")
    print(f"Comparison CSV saved to: {comparison_csv_path}")
    print(f"Qualitative report saved to: {qualitative_report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

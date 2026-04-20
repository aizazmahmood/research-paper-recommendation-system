#!/usr/bin/env python3
"""Run the citation-aware hybrid reranker on the frozen temporal split."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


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
from recommender_system.citation_features import build_candidate_citation_feature_map, build_history_citation_profile
from recommender_system.config import get_settings
from recommender_system.corpus_policy import (
    DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX,
    DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX,
    DEFAULT_HYBRID_RERANK_DEPTH,
    DEFAULT_HYBRID_RERANKER_OUTPUT_PREFIX,
    DEFAULT_MODEL_COMPARISON_V3_OUTPUT_PREFIX,
    DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX,
    DEFAULT_QUALITATIVE_INSPECTION_COUNT,
    DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX,
    DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX,
)
from recommender_system.dense_baselines import (
    DenseBaselineDependencyError,
    load_embedding_artifacts,
    score_dense_candidate_ids,
)
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.metrics import aggregate_metric_rows, compute_binary_ranking_metrics
from recommender_system.preprocess import load_raw_work_index
from recommender_system.rerankers import (
    HYBRID_FEATURE_DIAGNOSTIC_FIELDS,
    HybridRerankerConfig,
    build_feature_diagnostic_rows,
    rerank_dense_candidates,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the dense-first citation-aware hybrid reranker on the frozen temporal split."
    )
    parser.add_argument("--preprocessed-path", type=Path, default=None)
    parser.add_argument("--temporal-instances-path", type=Path, default=None)
    parser.add_argument("--temporal-summary-path", type=Path, default=None)
    parser.add_argument("--corpus-metadata-path", type=Path, default=None)
    parser.add_argument("--dense-summary-path", type=Path, default=None)
    parser.add_argument("--dense-embedding-matrix-path", type=Path, default=None)
    parser.add_argument("--dense-embedding-metadata-path", type=Path, default=None)
    parser.add_argument("--popularity-summary-path", type=Path, default=None)
    parser.add_argument("--popularity-instance-path", type=Path, default=None)
    parser.add_argument("--tfidf-summary-path", type=Path, default=None)
    parser.add_argument("--tfidf-instance-path", type=Path, default=None)
    parser.add_argument("--output-prefix", default=DEFAULT_HYBRID_RERANKER_OUTPUT_PREFIX)
    parser.add_argument("--comparison-prefix", default=DEFAULT_MODEL_COMPARISON_V3_OUTPUT_PREFIX)
    parser.add_argument("--rerank-depth", type=int, default=DEFAULT_HYBRID_RERANK_DEPTH)
    parser.add_argument("--qualitative-count", type=int, default=DEFAULT_QUALITATIVE_INSPECTION_COUNT)
    return parser.parse_args()


def _load_metric_lookup(instance_metric_path: Path) -> dict[tuple[str, str], list[str]]:
    rows = load_csv_records(instance_metric_path)
    return {
        (row["proxy_user_id"], row["heldout_work_id"]): json.loads(row["top_10_recommendation_ids"])
        for row in rows
    }


def _coerce_existing_path(path_value: str | Path) -> Path:
    raw_value = str(path_value)
    candidate_paths = [Path(raw_value)]
    normalized = raw_value.replace("\\", "/")

    if normalized.startswith("/mnt/") and len(normalized) > 6:
        drive_letter = normalized[5].upper()
        remainder = normalized[6:].lstrip("/")
        candidate_paths.append(Path(f"{drive_letter}:/{remainder}"))
    elif len(normalized) > 2 and normalized[1] == ":":
        drive_letter = normalized[0].lower()
        remainder = normalized[2:].lstrip("/")
        candidate_paths.append(Path(f"/mnt/{drive_letter}/{remainder}"))

    for candidate_path in candidate_paths:
        if candidate_path.exists():
            return candidate_path

    return candidate_paths[0]


def _write_rows_csv(rows: list[dict[str, Any]], output_path: Path, fieldnames: list[str]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})
    return output_path


def _normalise_summary_for_comparison(summary: dict[str, Any], *, model_name: str) -> dict[str, Any]:
    return {
        **summary,
        "model_name": model_name,
        "dataset_size_used": summary.get("dataset_size_used", summary.get("evaluated_instances", 0)),
    }


def _build_comparison_rows(*summaries: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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


def _metric_delta_rows(
    hybrid_summary: dict[str, Any],
    baseline_summaries: dict[str, dict[str, Any]],
) -> dict[str, dict[str, float]]:
    hybrid_metrics = hybrid_summary["aggregate_metrics"]
    output: dict[str, dict[str, float]] = {}
    for label, summary in baseline_summaries.items():
        baseline_metrics = summary["aggregate_metrics"]
        output[label] = {
            metric_name: round(hybrid_metrics[metric_name] - baseline_metrics[metric_name], 6)
            for metric_name in hybrid_metrics
        }
    return output


def _render_hybrid_report(summary: dict[str, Any], *, title: str) -> str:
    metrics = summary["aggregate_metrics"]
    diagnostics = summary["feature_diagnostics"]
    lines = [
        f"# {title}",
        "",
        f"- Final dataset size used: {summary['dataset_size_used']}",
        f"- Rerank depth: {summary['rerank_depth']}",
        "- First-stage retrieval: dense semantic centroid ranking from the frozen pretrained encoder embeddings",
        "- Hybrid score: fixed linear combination of dense similarity plus temporally safe citation-aware features inside the rerank pool",
        "- Candidate pools are reused exactly from the frozen temporal split; no held-out paper content or references are used in scoring",
        "",
        "## Fixed Hybrid Weights",
        "",
    ]
    for feature_name, weight in summary["feature_weights"].items():
        lines.append(f"- `{feature_name}`: {weight}")

    lines.extend(
        [
            "",
            "## Aggregate Metrics",
            "",
            f"- Precision@5: {metrics['precision_at_5']}",
            f"- Precision@10: {metrics['precision_at_10']}",
            f"- Recall@5: {metrics['recall_at_5']}",
            f"- Recall@10: {metrics['recall_at_10']}",
            f"- nDCG@5: {metrics['ndcg_at_5']}",
            f"- nDCG@10: {metrics['ndcg_at_10']}",
            f"- MRR: {metrics['mrr']}",
            "",
            "## Diagnostics",
            "",
            f"- Mean top-10 positions changed after reranking: {diagnostics.get('rerank_effect::mean_top_10_changed_count', 0.0)}",
            f"- Instances with any top-10 change: {diagnostics.get('rerank_effect::instances_with_top_10_change', 0)}",
            f"- Total relevant promotions into top 10 vs dense: {diagnostics.get('rerank_effect::total_relevant_promoted_into_top_10', 0)}",
            "",
            "## Caveats",
            "",
            "- The dense first-stage retrieval still inherits the fixed corpus snapshot and frozen split used for all baseline comparisons.",
            "- Many proxy users still have short training histories, so citation-aware signals are intentionally lightweight and sparse.",
            "- Relevance remains derived from held-out references rather than explicit user feedback.",
        ]
    )
    return "\n".join(lines)


def _format_feature_explanation(feature_row: dict[str, Any] | None) -> str:
    if not feature_row:
        return "no citation-aware signals recorded"

    parts: list[str] = []
    if feature_row.get("candidate_in_history_references", 0.0) > 0.0:
        parts.append("candidate referenced in training history")
    frequency = float(feature_row.get("candidate_history_reference_frequency", 0.0))
    if frequency > 0.0:
        parts.append(f"history reference frequency={frequency:.0f}")
    overlap = float(feature_row.get("candidate_references_history_overlap_jaccard", 0.0))
    if overlap > 0.0:
        parts.append(f"reference-overlap jaccard={overlap:.3f}")
    if feature_row.get("candidate_cites_training_work", 0.0) > 0.0:
        parts.append("candidate cites a training work")
    if not parts:
        return "dense score only within rerank pool"
    return "; ".join(parts)


def _render_qualitative_report(
    temporal_instances: list[dict[str, str]],
    popularity_lookup: dict[tuple[str, str], list[str]],
    tfidf_lookup: dict[tuple[str, str], list[str]],
    dense_lookup: dict[tuple[str, str], list[str]],
    hybrid_lookup: dict[tuple[str, str], list[str]],
    feature_lookup: dict[tuple[str, str], dict[str, dict[str, Any]]],
    instance_comparison_lookup: dict[tuple[str, str], dict[str, Any]],
    work_index: dict[str, dict[str, Any]],
    *,
    sample_size: int,
    title: str,
) -> str:
    lines = [f"# {title}", ""]

    selected_instances = sorted(
        temporal_instances,
        key=lambda instance: (
            -int(
                instance_comparison_lookup.get(
                    (instance["proxy_user_id"], instance["heldout_work_id"]),
                    {},
                ).get("relevant_promoted_into_top_10_count", 0)
            ),
            -int(
                instance_comparison_lookup.get(
                    (instance["proxy_user_id"], instance["heldout_work_id"]),
                    {},
                ).get("top_10_changed_count", 0)
            ),
            instance["proxy_user_id"],
            instance["heldout_work_id"],
        ),
    )[:sample_size]

    for instance in selected_instances:
        key = (instance["proxy_user_id"], instance["heldout_work_id"])
        heldout_title = work_index.get(instance["heldout_work_id"], {}).get("title_final") or instance["heldout_work_id"]
        relevant_ids = set(json.loads(instance["valid_relevant_work_ids"]))
        dense_top_10 = dense_lookup.get(key, [])
        hybrid_top_10 = hybrid_lookup.get(key, [])
        hybrid_feature_rows = feature_lookup.get(key, {})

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
            ("Hybrid Top 10", hybrid_lookup),
        ]:
            lines.append(f"### {label}")
            lines.append("")
            for rank_index, work_id in enumerate(lookup.get(key, [])[:10], start=1):
                title_value = work_index.get(work_id, {}).get("title_final") or work_id
                relevant_marker = " [relevant]" if work_id in relevant_ids else ""
                extra = ""
                if label == "Hybrid Top 10":
                    feature_row = hybrid_feature_rows.get(work_id)
                    dense_rank = feature_row.get("dense_rank_before") if feature_row else None
                    if isinstance(dense_rank, int) and dense_rank > rank_index:
                        extra = f" [promoted from dense rank {dense_rank}; {_format_feature_explanation(feature_row)}]"
                    elif feature_row:
                        extra = f" [{_format_feature_explanation(feature_row)}]"
                lines.append(f"- {rank_index}. {title_value}{relevant_marker}{extra}")
            lines.append("")

        promoted_work_ids = [
            work_id for work_id in hybrid_top_10 if work_id in relevant_ids and work_id not in set(dense_top_10)
        ]
        lines.append("### Hybrid Promotions")
        lines.append("")
        if not promoted_work_ids:
            lines.append("- No relevant items entered the hybrid top 10 beyond the dense top 10 for this instance.")
        else:
            for work_id in promoted_work_ids:
                title_value = work_index.get(work_id, {}).get("title_final") or work_id
                lines.append(
                    f"- {title_value}: {_format_feature_explanation(hybrid_feature_rows.get(work_id))}"
                )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("run_hybrid_reranker")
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
    dense_summary_path = args.dense_summary_path or (
        results_dir / f"{DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX}_summary.json"
    )
    dense_embedding_matrix_path = args.dense_embedding_matrix_path or (
        settings.processed_data_dir / f"{DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX}_embeddings.npy"
    )
    dense_embedding_metadata_path = args.dense_embedding_metadata_path or (
        settings.processed_data_dir / f"{DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX}_embedding_metadata.json"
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

    preprocessed_path = _coerce_existing_path(preprocessed_path)
    temporal_instances_path = _coerce_existing_path(temporal_instances_path)
    temporal_summary_path = _coerce_existing_path(temporal_summary_path)
    corpus_metadata_path = _coerce_existing_path(corpus_metadata_path)
    dense_summary_path = _coerce_existing_path(dense_summary_path)
    dense_embedding_matrix_path = _coerce_existing_path(dense_embedding_matrix_path)
    dense_embedding_metadata_path = _coerce_existing_path(dense_embedding_metadata_path)
    popularity_summary_path = _coerce_existing_path(popularity_summary_path)
    popularity_instance_path = _coerce_existing_path(popularity_instance_path)
    tfidf_summary_path = _coerce_existing_path(tfidf_summary_path)
    tfidf_instance_path = _coerce_existing_path(tfidf_instance_path)

    required_paths = [
        preprocessed_path,
        temporal_instances_path,
        temporal_summary_path,
        corpus_metadata_path,
        dense_summary_path,
        dense_embedding_matrix_path,
        dense_embedding_metadata_path,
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

    corpus_metadata = json.loads(corpus_metadata_path.read_text(encoding="utf-8"))
    raw_page_paths = [_coerce_existing_path(path_string) for path_string in corpus_metadata.get("raw_page_paths", [])]
    if not raw_page_paths:
        logger.error("Corpus metadata does not contain raw page paths: %s", corpus_metadata_path)
        return 1

    preprocessed_records = load_csv_records(preprocessed_path)
    temporal_instances = load_csv_records(temporal_instances_path)
    work_index = build_preprocessed_work_index(preprocessed_records)
    raw_work_index = load_raw_work_index(raw_page_paths)

    try:
        work_ids, embeddings, embedding_metadata = load_embedding_artifacts(
            matrix_input_path=dense_embedding_matrix_path,
            metadata_input_path=dense_embedding_metadata_path,
        )
    except DenseBaselineDependencyError as exc:
        logger.error("%s", exc)
        return 1

    work_id_to_index = {work_id: index for index, work_id in enumerate(work_ids)}
    hybrid_config = HybridRerankerConfig(rerank_depth=args.rerank_depth)
    metric_rows: list[dict[str, Any]] = []
    rerank_feature_rows: list[dict[str, Any]] = []
    instance_comparison_rows: list[dict[str, Any]] = []
    dense_lookup: dict[tuple[str, str], list[str]] = {}
    hybrid_lookup: dict[tuple[str, str], list[str]] = {}
    feature_lookup: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    zero_profile_vector_instances = 0

    for instance in temporal_instances:
        key = (instance["proxy_user_id"], instance["heldout_work_id"])
        train_work_ids = json.loads(instance["train_work_ids"])
        candidate_work_ids = json.loads(instance["candidate_work_ids"])
        valid_relevant_work_ids = json.loads(instance["valid_relevant_work_ids"])
        relevant_id_set = set(valid_relevant_work_ids)

        dense_scored_candidates, zero_profile_vector = score_dense_candidate_ids(
            train_work_ids,
            candidate_work_ids,
            work_id_to_index=work_id_to_index,
            embeddings=embeddings,
        )
        if zero_profile_vector:
            zero_profile_vector_instances += 1

        history_profile = build_history_citation_profile(train_work_ids, raw_work_index)
        rerank_candidate_ids = [work_id for work_id, _score in dense_scored_candidates[: hybrid_config.rerank_depth]]
        candidate_feature_map = build_candidate_citation_feature_map(
            rerank_candidate_ids,
            raw_work_index,
            history_profile,
        )
        hybrid_ranked_ids, rerank_rows, rerank_summary = rerank_dense_candidates(
            dense_scored_candidates,
            candidate_feature_map,
            config=hybrid_config,
        )

        dense_top_10 = [work_id for work_id, _score in dense_scored_candidates[:10]]
        hybrid_top_10 = hybrid_ranked_ids[:10]
        dense_lookup[key] = dense_top_10
        hybrid_lookup[key] = hybrid_top_10
        feature_lookup[key] = {row["work_id"]: row for row in rerank_rows}

        metrics = compute_binary_ranking_metrics(
            hybrid_ranked_ids,
            relevant_id_set,
            include_mrr=True,
        )
        metric_rows.append(
            {
                "proxy_user_id": instance["proxy_user_id"],
                "proxy_user_name": instance.get("proxy_user_name"),
                "heldout_work_id": instance["heldout_work_id"],
                "train_work_count": int(instance["train_work_count"]),
                "valid_relevant_count": len(valid_relevant_work_ids),
                "candidate_count": len(candidate_work_ids),
                "precision_at_5": metrics["precision_at_5"],
                "precision_at_10": metrics["precision_at_10"],
                "recall_at_5": metrics["recall_at_5"],
                "recall_at_10": metrics["recall_at_10"],
                "ndcg_at_5": metrics["ndcg_at_5"],
                "ndcg_at_10": metrics["ndcg_at_10"],
                "mrr": metrics["mrr"],
                "top_10_recommendation_ids": json.dumps(hybrid_top_10),
            }
        )

        relevant_promoted_into_top_10 = [
            work_id for work_id in hybrid_top_10 if work_id in relevant_id_set and work_id not in set(dense_top_10)
        ]
        instance_comparison_rows.append(
            {
                "proxy_user_id": instance["proxy_user_id"],
                "heldout_work_id": instance["heldout_work_id"],
                "top_10_changed_count": rerank_summary["top_10_changed_count"],
                "relevant_promoted_into_top_10_count": len(relevant_promoted_into_top_10),
                "rerank_depth_used": rerank_summary["rerank_depth_used"],
            }
        )

        for row in rerank_rows:
            rerank_feature_rows.append(
                {
                    **row,
                    "proxy_user_id": instance["proxy_user_id"],
                    "heldout_work_id": instance["heldout_work_id"],
                    "is_relevant": float(row["work_id"] in relevant_id_set),
                    "is_dense_top_10": float(row["work_id"] in set(dense_top_10)),
                    "is_hybrid_top_10": float(row["work_id"] in set(hybrid_top_10)),
                }
            )

    aggregate_metric_fields = [
        "precision_at_5",
        "precision_at_10",
        "recall_at_5",
        "recall_at_10",
        "ndcg_at_5",
        "ndcg_at_10",
        "mrr",
    ]
    aggregate_metrics = aggregate_metric_rows(metric_rows, aggregate_metric_fields)

    popularity_summary = _normalise_summary_for_comparison(
        json.loads(popularity_summary_path.read_text(encoding="utf-8")),
        model_name="popularity",
    )
    tfidf_summary = _normalise_summary_for_comparison(
        json.loads(tfidf_summary_path.read_text(encoding="utf-8")),
        model_name="tfidf",
    )
    dense_summary = _normalise_summary_for_comparison(
        json.loads(dense_summary_path.read_text(encoding="utf-8")),
        model_name="dense_semantic",
    )

    feature_diagnostic_rows = build_feature_diagnostic_rows(rerank_feature_rows, instance_comparison_rows)
    feature_diagnostics = {
        f"{row['category']}::{row['name']}": row["value"] for row in feature_diagnostic_rows
    }

    hybrid_summary = {
        "model_name": "hybrid_citation_reranker",
        "evaluated_instances": len(metric_rows),
        "dataset_size_used": len(metric_rows),
        "aggregate_metrics": aggregate_metrics,
        "rerank_depth": hybrid_config.rerank_depth,
        "candidate_count_stats": temporal_summary.get("candidate_count_stats", {}),
        "train_profile_size_stats": temporal_summary.get("train_profile_size_stats", {}),
        "valid_relevance_count_stats": temporal_summary.get("valid_relevance_count_stats", {}),
        "feature_weights": hybrid_config.feature_weights(),
        "feature_diagnostics": feature_diagnostics,
        "zero_profile_vector_instances": zero_profile_vector_instances,
        "dense_model_name": embedding_metadata.get("model_name"),
        "dense_summary_path": str(dense_summary_path),
        "dense_embedding_matrix_path": str(dense_embedding_matrix_path),
        "dense_embedding_metadata_path": str(dense_embedding_metadata_path),
        "temporal_instances_path": str(temporal_instances_path),
        "temporal_summary_path": str(temporal_summary_path),
        "preprocessed_path": str(preprocessed_path),
        "corpus_metadata_path": str(corpus_metadata_path),
        "output_prefix": args.output_prefix,
        "candidate_pool_definition": "frozen candidate_work_ids from the temporal evaluation dataset",
        "first_stage_definition": "dense semantic centroid ranking within the frozen candidate pool",
        "citation_feature_definition": {
            "candidate_in_history_references": "1 if the candidate id appears in the union of training-paper references.",
            "candidate_history_reference_frequency": "How many training papers referenced the candidate id.",
            "candidate_references_history_overlap_count": "Count overlap between candidate references and the union of training references.",
            "candidate_references_history_overlap_jaccard": "Jaccard overlap between candidate references and the union of training references.",
            "candidate_cites_training_work": "1 if the candidate references any training work id.",
        },
        "leakage_precaution": (
            "The reranker reuses the frozen split and candidate pools, excludes the held-out paper from the user profile, "
            "uses only training-paper references and candidate metadata available before the held-out cutoff, and does not use "
            "held-out references, future incoming citations, or future co-citation signals."
        ),
    }

    comparison_rows = _build_comparison_rows(
        popularity_summary,
        tfidf_summary,
        dense_summary,
        hybrid_summary,
    )
    metric_deltas = _metric_delta_rows(
        hybrid_summary,
        {
            "vs_popularity": popularity_summary,
            "vs_tfidf": tfidf_summary,
            "vs_dense": dense_summary,
        },
    )
    hybrid_summary["comparison_deltas"] = metric_deltas

    instance_metrics_path = results_dir / f"{args.output_prefix}_instance_metrics.csv"
    summary_path = results_dir / f"{args.output_prefix}_summary.json"
    report_path = results_dir / f"{args.output_prefix}_report.md"
    diagnostics_path = results_dir / f"{args.output_prefix}_feature_diagnostics.csv"
    qualitative_report_path = results_dir / f"{args.output_prefix}_qualitative_examples.md"
    comparison_csv_path = results_dir / f"{args.comparison_prefix}.csv"
    comparison_md_path = results_dir / f"{args.comparison_prefix}.md"

    write_instance_metrics_csv(metric_rows, instance_metrics_path)
    _write_rows_csv(feature_diagnostic_rows, diagnostics_path, HYBRID_FEATURE_DIAGNOSTIC_FIELDS)
    summary_path.write_text(json.dumps(hybrid_summary, indent=2), encoding="utf-8")
    report_path.write_text(
        _render_hybrid_report(hybrid_summary, title=f"{args.output_prefix} Report"),
        encoding="utf-8",
    )
    write_model_comparison_csv(comparison_rows, comparison_csv_path)
    comparison_md_path.write_text(
        render_model_comparison_report(comparison_rows, title=f"{args.comparison_prefix} Report"),
        encoding="utf-8",
    )

    popularity_lookup = _load_metric_lookup(popularity_instance_path)
    tfidf_lookup = _load_metric_lookup(tfidf_instance_path)
    instance_comparison_lookup = {
        (row["proxy_user_id"], row["heldout_work_id"]): row for row in instance_comparison_rows
    }
    qualitative_report_path.write_text(
        _render_qualitative_report(
            temporal_instances,
            popularity_lookup,
            tfidf_lookup,
            dense_lookup,
            hybrid_lookup,
            feature_lookup,
            instance_comparison_lookup,
            work_index,
            sample_size=args.qualitative_count,
            title=f"{args.output_prefix} Qualitative Examples",
        ),
        encoding="utf-8",
    )

    print("Hybrid reranker run succeeded.")
    print(f"Frozen instances used: {hybrid_summary['dataset_size_used']}")
    print(f"Rerank depth: {hybrid_summary['rerank_depth']}")
    print(f"Precision@5: {hybrid_summary['aggregate_metrics']['precision_at_5']}")
    print(f"Precision@10: {hybrid_summary['aggregate_metrics']['precision_at_10']}")
    print(f"Recall@5: {hybrid_summary['aggregate_metrics']['recall_at_5']}")
    print(f"Recall@10: {hybrid_summary['aggregate_metrics']['recall_at_10']}")
    print(f"nDCG@5: {hybrid_summary['aggregate_metrics']['ndcg_at_5']}")
    print(f"nDCG@10: {hybrid_summary['aggregate_metrics']['ndcg_at_10']}")
    print(f"MRR: {hybrid_summary['aggregate_metrics']['mrr']}")
    print(f"Diagnostics CSV saved to: {diagnostics_path}")
    print(f"Hybrid metrics saved to: {instance_metrics_path}")
    print(f"Comparison CSV saved to: {comparison_csv_path}")
    print(f"Qualitative report saved to: {qualitative_report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

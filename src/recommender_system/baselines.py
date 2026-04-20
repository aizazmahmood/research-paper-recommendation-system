"""Baseline helpers for recommendation experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from recommender_system.metrics import DEFAULT_TOPK_VALUES, aggregate_metric_rows, compute_binary_ranking_metrics


COMMON_INSTANCE_METRIC_FIELDS = [
    "proxy_user_id",
    "proxy_user_name",
    "heldout_work_id",
    "train_work_count",
    "valid_relevant_count",
    "candidate_count",
    "precision_at_5",
    "precision_at_10",
    "recall_at_5",
    "recall_at_10",
    "ndcg_at_5",
    "ndcg_at_10",
    "mrr",
    "top_10_recommendation_ids",
]

POPULARITY_INSTANCE_METRIC_FIELDS = COMMON_INSTANCE_METRIC_FIELDS
MODEL_COMPARISON_FIELDS = [
    "model_name",
    "valid_instance_count",
    "precision_at_5",
    "precision_at_10",
    "recall_at_5",
    "recall_at_10",
    "ndcg_at_5",
    "ndcg_at_10",
    "mrr",
]


def _parse_int(value: Any) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def load_csv_records(input_path: Path) -> list[dict[str, str]]:
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_preprocessed_work_index(preprocessed_records: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    return {
        record["work_id"]: {
            "work_id": record["work_id"],
            "title_final": record.get("title_final"),
            "combined_text": record.get("combined_text") or "",
            "publication_year": _parse_int(record.get("publication_year")),
            "publication_date": record.get("publication_date"),
            "cited_by_count": _parse_int(record.get("cited_by_count")),
        }
        for record in preprocessed_records
        if record.get("work_id")
    }


def rank_candidate_ids_by_popularity(
    candidate_work_ids: list[str],
    work_index: dict[str, dict[str, Any]],
) -> list[str]:
    return sorted(
        candidate_work_ids,
        key=lambda work_id: (
            -work_index.get(work_id, {}).get("cited_by_count", 0),
            work_id,
        ),
    )


def evaluate_popularity_baseline(
    temporal_instances: list[dict[str, str]],
    work_index: dict[str, dict[str, Any]],
    *,
    ks: tuple[int, ...] = DEFAULT_TOPK_VALUES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metric_rows: list[dict[str, Any]] = []

    for instance in temporal_instances:
        candidate_work_ids = json.loads(instance["candidate_work_ids"])
        valid_relevant_work_ids = json.loads(instance["valid_relevant_work_ids"])
        ranked_ids = rank_candidate_ids_by_popularity(candidate_work_ids, work_index)
        relevant_id_set = set(valid_relevant_work_ids)
        metrics = compute_binary_ranking_metrics(ranked_ids, relevant_id_set, ks=ks, include_mrr=True)

        metric_rows.append(
            {
                "proxy_user_id": instance["proxy_user_id"],
                "proxy_user_name": instance.get("proxy_user_name"),
                "heldout_work_id": instance["heldout_work_id"],
                "train_work_count": _parse_int(instance.get("train_work_count")),
                "valid_relevant_count": len(valid_relevant_work_ids),
                "candidate_count": len(candidate_work_ids),
                "precision_at_5": metrics["precision_at_5"],
                "precision_at_10": metrics["precision_at_10"],
                "recall_at_5": metrics["recall_at_5"],
                "recall_at_10": metrics["recall_at_10"],
                "ndcg_at_5": metrics["ndcg_at_5"],
                "ndcg_at_10": metrics["ndcg_at_10"],
                "mrr": metrics["mrr"],
                "top_10_recommendation_ids": json.dumps(ranked_ids[:10]),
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
    candidate_counts = [row["candidate_count"] for row in metric_rows]

    summary = {
        "evaluated_instances": len(metric_rows),
        "aggregate_metrics": aggregate_metrics,
        "candidate_count_min": min(candidate_counts) if candidate_counts else 0,
        "candidate_count_max": max(candidate_counts) if candidate_counts else 0,
    }

    return metric_rows, summary


def write_instance_metrics_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COMMON_INSTANCE_METRIC_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in COMMON_INSTANCE_METRIC_FIELDS})

    return output_path


def write_model_comparison_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MODEL_COMPARISON_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in MODEL_COMPARISON_FIELDS})

    return output_path


def render_model_comparison_report(rows: list[dict[str, Any]], *, title: str) -> str:
    lines = [f"# {title}", "", "## Aggregate Comparison", ""]
    for row in rows:
        lines.append(
            f"- {row['model_name']}: "
            f"P@5={row['precision_at_5']}, "
            f"P@10={row['precision_at_10']}, "
            f"R@5={row['recall_at_5']}, "
            f"R@10={row['recall_at_10']}, "
            f"nDCG@5={row['ndcg_at_5']}, "
            f"nDCG@10={row['ndcg_at_10']}, "
            f"MRR={row['mrr']}"
        )
    return "\n".join(lines)


def render_popularity_report(summary: dict[str, Any], *, title: str) -> str:
    metrics = summary["aggregate_metrics"]
    lines = [
        f"# {title}",
        "",
        f"- Final dataset size used: {summary['evaluated_instances']}",
        "- Popularity score: global `cited_by_count` descending within each frozen candidate pool",
        "- Candidate pools are restricted to corpus items published on or before the held-out timestamp, excluding the held-out work and the user training history",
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
        "## Caveats",
        "",
        "- The corpus snapshot was built with deterministic `cited_by_count:desc` ordering, so item popularity and corpus inclusion are not independent.",
        "- Many proxy users still have small train profiles, so this baseline is running on a shallow-history evaluation set.",
        "- Relevance is derived from filtered references in the held-out paper, not from explicit user feedback.",
    ]
    return "\n".join(lines)

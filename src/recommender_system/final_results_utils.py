"""Shared helpers for final dissertation result packaging."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from recommender_system.config import Settings
from recommender_system.corpus_policy import (
    DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX,
    DEFAULT_HYBRID_RERANKER_OUTPUT_PREFIX,
    DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX,
    DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX,
    DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX,
)


METRIC_FIELDS = [
    "precision_at_5",
    "precision_at_10",
    "recall_at_5",
    "recall_at_10",
    "ndcg_at_5",
    "ndcg_at_10",
    "mrr",
]

INSTANCE_ID_FIELDS = ["proxy_user_id", "heldout_work_id"]

MODEL_SPECS = [
    {
        "key": "popularity",
        "display_name": "Popularity",
        "summary_filename": f"{DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX}_summary.json",
        "instance_filename": f"{DEFAULT_POPULARITY_BASELINE_OUTPUT_PREFIX}_instance_metrics.csv",
    },
    {
        "key": "tfidf",
        "display_name": "TF-IDF",
        "summary_filename": f"{DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX}_summary.json",
        "instance_filename": f"{DEFAULT_TFIDF_BASELINE_OUTPUT_PREFIX}_instance_metrics.csv",
    },
    {
        "key": "dense_semantic",
        "display_name": "Dense Semantic",
        "summary_filename": f"{DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX}_summary.json",
        "instance_filename": f"{DEFAULT_DENSE_BASELINE_OUTPUT_PREFIX}_instance_metrics.csv",
    },
    {
        "key": "hybrid_citation_reranker",
        "display_name": "Hybrid Citation-Aware",
        "summary_filename": f"{DEFAULT_HYBRID_RERANKER_OUTPUT_PREFIX}_summary.json",
        "instance_filename": f"{DEFAULT_HYBRID_RERANKER_OUTPUT_PREFIX}_instance_metrics.csv",
    },
]


@dataclass(frozen=True, slots=True)
class ModelResultBundle:
    key: str
    display_name: str
    summary_path: Path
    instance_metrics_path: Path
    summary: dict[str, Any]
    instance_metrics: pd.DataFrame


def coerce_existing_path(path_value: str | Path) -> Path:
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


def get_default_results_paths(settings: Settings) -> dict[str, Path]:
    results_dir = settings.repo_root / "results" / "tables"
    final_dir = settings.repo_root / "results" / "final"
    figures_dir = settings.repo_root / "results" / "figures"
    return {
        "results_dir": results_dir,
        "final_dir": final_dir,
        "figures_dir": figures_dir,
        "temporal_summary_path": results_dir / f"{DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX}_summary.json",
        "hybrid_diagnostics_path": results_dir / f"{DEFAULT_HYBRID_RERANKER_OUTPUT_PREFIX}_feature_diagnostics.csv",
    }


def _load_summary_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_instance_metrics_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Instance metric file is empty: {path}")

    missing_columns = set(INSTANCE_ID_FIELDS + METRIC_FIELDS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"Instance metric file {path} is missing columns: {sorted(missing_columns)}")

    frame["instance_key"] = frame["proxy_user_id"].astype(str) + "::" + frame["heldout_work_id"].astype(str)
    return frame


def load_model_result_bundles(settings: Settings) -> tuple[list[ModelResultBundle], dict[str, Any]]:
    path_info = get_default_results_paths(settings)
    bundles: list[ModelResultBundle] = []

    for spec in MODEL_SPECS:
        summary_path = path_info["results_dir"] / spec["summary_filename"]
        instance_path = path_info["results_dir"] / spec["instance_filename"]
        if not summary_path.exists():
            raise FileNotFoundError(f"Required summary file not found: {summary_path}")
        if not instance_path.exists():
            raise FileNotFoundError(f"Required instance metric file not found: {instance_path}")

        summary = _load_summary_json(summary_path)
        bundles.append(
            ModelResultBundle(
                key=spec["key"],
                display_name=spec["display_name"],
                summary_path=summary_path,
                instance_metrics_path=instance_path,
                summary=summary,
                instance_metrics=_load_instance_metrics_csv(instance_path),
            )
        )

    verify_shared_instance_sets(bundles)
    temporal_summary = _load_summary_json(path_info["temporal_summary_path"])
    return bundles, temporal_summary


def verify_shared_instance_sets(bundles: list[ModelResultBundle]) -> int:
    if not bundles:
        raise ValueError("No model result bundles were loaded.")

    reference_keys = set(bundles[0].instance_metrics["instance_key"].tolist())
    reference_count = len(reference_keys)

    for bundle in bundles:
        instance_keys = set(bundle.instance_metrics["instance_key"].tolist())
        if instance_keys != reference_keys:
            raise ValueError(
                f"Model `{bundle.key}` does not use the same frozen instance set as the other models."
            )
        summary_count = int(
            bundle.summary.get("dataset_size_used", bundle.summary.get("evaluated_instances", reference_count))
        )
        if summary_count != reference_count:
            raise ValueError(
                f"Model `{bundle.key}` summary count ({summary_count}) does not match instance metric count ({reference_count})."
            )

    return reference_count


def build_aggregate_metrics_frame(bundles: list[ModelResultBundle]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        summary_count = int(
            bundle.summary.get("dataset_size_used", bundle.summary.get("evaluated_instances", len(bundle.instance_metrics)))
        )
        row = {
            "model_key": bundle.key,
            "model_name": bundle.display_name,
            "valid_instance_count": summary_count,
            "rerank_depth": bundle.summary.get("rerank_depth"),
        }
        for metric_name in METRIC_FIELDS:
            row[metric_name] = float(bundle.summary["aggregate_metrics"][metric_name])
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame["model_key"] = pd.Categorical(
        frame["model_key"],
        categories=[spec["key"] for spec in MODEL_SPECS],
        ordered=True,
    )
    frame = frame.sort_values("model_key").reset_index(drop=True)
    return frame


def build_delta_frame(aggregate_frame: pd.DataFrame, *, base_model_key: str) -> pd.DataFrame:
    base_row = aggregate_frame.loc[aggregate_frame["model_key"] == base_model_key]
    if base_row.empty:
        raise ValueError(f"Base model `{base_model_key}` is not present in the aggregate metrics frame.")

    base_series = base_row.iloc[0]
    rows: list[dict[str, Any]] = []
    for _, row in aggregate_frame.iterrows():
        if row["model_key"] == base_model_key:
            continue
        output_row = {
            "base_model_key": base_model_key,
            "base_model_name": base_series["model_name"],
            "comparison_model_key": row["model_key"],
            "comparison_model_name": row["model_name"],
        }
        for metric_name in METRIC_FIELDS:
            output_row[f"delta_{metric_name}"] = float(row[metric_name] - base_series[metric_name])
        rows.append(output_row)

    return pd.DataFrame(rows)


def build_per_instance_comparison_frame(bundles: list[ModelResultBundle]) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for bundle in bundles:
        selected_columns = INSTANCE_ID_FIELDS + ["proxy_user_name", "train_work_count", "valid_relevant_count", "candidate_count", "instance_key"]
        for metric_name in METRIC_FIELDS:
            selected_columns.append(metric_name)

        frame = bundle.instance_metrics[selected_columns].copy()
        rename_map = {
            metric_name: f"{bundle.key}_{metric_name}"
            for metric_name in METRIC_FIELDS
        }
        frame = frame.rename(columns=rename_map)

        shared_columns = ["instance_key"] + INSTANCE_ID_FIELDS
        if merged is None:
            merged = frame
        else:
            merged = merged.merge(
                frame[shared_columns + list(rename_map.values())],
                on=shared_columns,
                how="inner",
            )

    if merged is None:
        raise ValueError("No per-instance results were available for comparison.")

    score_columns = {
        bundle.key: f"{bundle.key}_ndcg_at_10"
        for bundle in bundles
    }
    model_display_map = {bundle.key: bundle.display_name for bundle in bundles}

    def _best_model(row: pd.Series) -> str:
        best_key = max(
            score_columns,
            key=lambda model_key: (float(row[score_columns[model_key]]), model_key),
        )
        return model_display_map[best_key]

    merged["best_model_on_ndcg_at_10"] = merged.apply(_best_model, axis=1)
    merged["hybrid_minus_dense_ndcg_at_10_gain"] = (
        merged["hybrid_citation_reranker_ndcg_at_10"] - merged["dense_semantic_ndcg_at_10"]
    )
    merged["hybrid_minus_tfidf_ndcg_at_10_gain"] = (
        merged["hybrid_citation_reranker_ndcg_at_10"] - merged["tfidf_ndcg_at_10"]
    )
    merged["tfidf_minus_popularity_ndcg_at_10_gain"] = (
        merged["tfidf_ndcg_at_10"] - merged["popularity_ndcg_at_10"]
    )
    merged["hybrid_minus_dense_mrr_gain"] = (
        merged["hybrid_citation_reranker_mrr"] - merged["dense_semantic_mrr"]
    )
    merged["hybrid_minus_tfidf_mrr_gain"] = (
        merged["hybrid_citation_reranker_mrr"] - merged["tfidf_mrr"]
    )
    merged["tfidf_minus_popularity_mrr_gain"] = (
        merged["tfidf_mrr"] - merged["popularity_mrr"]
    )
    return merged


def build_pairwise_win_loss_frame(
    per_instance_frame: pd.DataFrame,
    *,
    model_keys: list[str],
    metric_name: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for index, model_key_a in enumerate(model_keys):
        for model_key_b in model_keys[index + 1 :]:
            column_a = f"{model_key_a}_{metric_name}"
            column_b = f"{model_key_b}_{metric_name}"
            deltas = per_instance_frame[column_a] - per_instance_frame[column_b]
            rows.append(
                {
                    "metric_name": metric_name,
                    "model_a": model_key_a,
                    "model_b": model_key_b,
                    "model_a_wins": int((deltas > 0).sum()),
                    "model_b_wins": int((deltas < 0).sum()),
                    "ties": int((deltas == 0).sum()),
                    "mean_delta_a_minus_b": float(deltas.mean()),
                    "median_delta_a_minus_b": float(deltas.median()),
                }
            )

    return pd.DataFrame(rows)


def build_markdown_table(frame: pd.DataFrame, *, float_precision: int = 6) -> str:
    display_frame = frame.copy()
    for column in display_frame.columns:
        if pd.api.types.is_float_dtype(display_frame[column]):
            display_frame[column] = display_frame[column].map(
                lambda value: f"{value:.{float_precision}f}"
            )

    columns = list(display_frame.columns)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(str(display_frame.iloc[row_index][column]) for column in columns) + " |"
        for row_index in range(len(display_frame))
    ]
    return "\n".join([header, separator, *rows])


def summarize_metric_ordering(aggregate_frame: pd.DataFrame, metric_name: str) -> list[dict[str, Any]]:
    ordered = aggregate_frame.sort_values(metric_name, ascending=False)
    return [
        {
            "model_key": row["model_key"],
            "model_name": row["model_name"],
            "metric_value": float(row[metric_name]),
        }
        for _, row in ordered.iterrows()
    ]

#!/usr/bin/env python3
"""Generate dissertation-ready figures from the frozen four-model comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from recommender_system.config import get_settings
from recommender_system.final_results_utils import (
    METRIC_FIELDS,
    MODEL_SPECS,
    build_aggregate_metrics_frame,
    build_pairwise_win_loss_frame,
    build_per_instance_comparison_frame,
    get_default_results_paths,
    load_model_result_bundles,
)
from recommender_system.logging_utils import configure_logging, get_logger


MODEL_COLOR_MAP = {
    "popularity": "#7f7f7f",
    "tfidf": "#1f77b4",
    "dense_semantic": "#2ca02c",
    "hybrid_citation_reranker": "#d62728",
}

DISPLAY_NAME_MAP = {spec["key"]: spec["display_name"] for spec in MODEL_SPECS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate dissertation-ready figures from the frozen four-model comparison."
    )
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--final-dir", type=Path, default=None)
    return parser.parse_args()


def _load_or_build_inputs(settings, final_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    aggregate_path = final_dir / "final_model_metrics.csv"
    per_instance_path = final_dir / "per_instance_model_comparison.csv"
    win_loss_path = final_dir / "per_instance_win_loss_summary.csv"

    if aggregate_path.exists() and per_instance_path.exists() and win_loss_path.exists():
        return (
            pd.read_csv(aggregate_path),
            pd.read_csv(per_instance_path),
            pd.read_csv(win_loss_path),
        )

    bundles, _temporal_summary = load_model_result_bundles(settings)
    aggregate_frame = build_aggregate_metrics_frame(bundles)
    per_instance_frame = build_per_instance_comparison_frame(bundles)
    win_loss_frame = pd.concat(
        [
            build_pairwise_win_loss_frame(
                per_instance_frame,
                model_keys=[spec["key"] for spec in MODEL_SPECS],
                metric_name="ndcg_at_10",
            ),
            build_pairwise_win_loss_frame(
                per_instance_frame,
                model_keys=[spec["key"] for spec in MODEL_SPECS],
                metric_name="mrr",
            ),
        ],
        ignore_index=True,
    )
    return aggregate_frame, per_instance_frame, win_loss_frame


def _save_figure(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return path


def _figure_1_all_metrics(aggregate_frame: pd.DataFrame, output_path: Path) -> Path:
    metric_labels = ["P@5", "P@10", "R@5", "R@10", "nDCG@5", "nDCG@10", "MRR"]
    x = np.arange(len(metric_labels))
    width = 0.18

    plt.figure(figsize=(12, 6))
    for idx, spec in enumerate(MODEL_SPECS):
        row = aggregate_frame.loc[aggregate_frame["model_key"] == spec["key"]].iloc[0]
        y_values = [float(row[metric]) for metric in METRIC_FIELDS]
        plt.bar(
            x + (idx - 1.5) * width,
            y_values,
            width=width,
            label=spec["display_name"],
            color=MODEL_COLOR_MAP[spec["key"]],
        )

    plt.xticks(x, metric_labels)
    plt.ylabel("Metric value")
    plt.title("Model Comparison Across Aggregate Metrics")
    plt.legend()
    return _save_figure(output_path)


def _figure_2_topk_focus(aggregate_frame: pd.DataFrame, output_path: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
    metric_pairs = [
        ("precision_at_5", "precision_at_10", "Precision"),
        ("recall_at_5", "recall_at_10", "Recall"),
        ("ndcg_at_5", "ndcg_at_10", "nDCG"),
    ]
    ks = [5, 10]

    for axis, (metric_5, metric_10, title) in zip(axes, metric_pairs, strict=False):
        for spec in MODEL_SPECS:
            row = aggregate_frame.loc[aggregate_frame["model_key"] == spec["key"]].iloc[0]
            axis.plot(
                ks,
                [float(row[metric_5]), float(row[metric_10])],
                marker="o",
                linewidth=2,
                label=spec["display_name"],
                color=MODEL_COLOR_MAP[spec["key"]],
            )
        axis.set_title(title)
        axis.set_xticks(ks)
        axis.set_xlabel("K")
        axis.set_ylabel("Metric value")
        axis.grid(alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Top-K Precision, Recall, and nDCG Comparison", y=1.14)
    return _save_figure(output_path)


def _figure_3_ndcg_distribution(per_instance_frame: pd.DataFrame, output_path: Path) -> Path:
    data = [per_instance_frame[f"{spec['key']}_ndcg_at_10"].to_numpy() for spec in MODEL_SPECS]
    labels = [spec["display_name"] for spec in MODEL_SPECS]

    plt.figure(figsize=(10, 5.5))
    box = plt.boxplot(data, tick_labels=labels, patch_artist=True)
    for patch, spec in zip(box["boxes"], MODEL_SPECS, strict=False):
        patch.set_facecolor(MODEL_COLOR_MAP[spec["key"]])
        patch.set_alpha(0.5)
    plt.ylabel("Per-instance nDCG@10")
    plt.title("Per-Instance nDCG@10 Distribution by Model")
    plt.xticks(rotation=10)
    return _save_figure(output_path)


def _figure_4_win_counts(win_loss_frame: pd.DataFrame, output_path: Path) -> Path:
    ndcg_frame = win_loss_frame.loc[win_loss_frame["metric_name"] == "ndcg_at_10"].copy()
    win_totals = {spec["key"]: 0 for spec in MODEL_SPECS}
    tie_total = int(ndcg_frame["ties"].sum())

    for _, row in ndcg_frame.iterrows():
        win_totals[row["model_a"]] += int(row["model_a_wins"])
        win_totals[row["model_b"]] += int(row["model_b_wins"])

    labels = [spec["display_name"] for spec in MODEL_SPECS] + ["Ties"]
    values = [win_totals[spec["key"]] for spec in MODEL_SPECS] + [tie_total]
    colors = [MODEL_COLOR_MAP[spec["key"]] for spec in MODEL_SPECS] + ["#bbbbbb"]

    plt.figure(figsize=(10, 5))
    plt.bar(labels, values, color=colors)
    plt.ylabel("Pairwise per-instance win count")
    plt.title("Total Pairwise nDCG@10 Wins Across Models")
    plt.xticks(rotation=10)
    return _save_figure(output_path)


def _figure_5_hybrid_gain_distribution(per_instance_frame: pd.DataFrame, output_path: Path) -> Path:
    gains = per_instance_frame["hybrid_minus_dense_ndcg_at_10_gain"]
    mean_gain = float(gains.mean())

    plt.figure(figsize=(10, 5))
    plt.hist(gains, bins=20, color=MODEL_COLOR_MAP["hybrid_citation_reranker"], alpha=0.75)
    plt.axvline(0.0, color="black", linestyle="--", linewidth=1)
    plt.axvline(mean_gain, color="#1f77b4", linestyle="-", linewidth=1.5, label=f"Mean gain = {mean_gain:.4f}")
    plt.xlabel("Hybrid minus dense nDCG@10 gain")
    plt.ylabel("Instance count")
    plt.title("Hybrid vs Dense Per-Instance nDCG@10 Gain Distribution")
    plt.legend()
    return _save_figure(output_path)


def _figure_6_hybrid_diagnostics(diagnostics_path: Path, output_path: Path) -> Path:
    diagnostics = pd.read_csv(diagnostics_path)
    value_lookup = {
        f"{row['category']}::{row['name']}": row["value"]
        for _, row in diagnostics.iterrows()
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    count_labels = ["Top-10 changes", "Relevant promotions"]
    count_values = [
        float(value_lookup.get("rerank_effect::instances_with_top_10_change", 0.0)),
        float(value_lookup.get("rerank_effect::total_relevant_promoted_into_top_10", 0.0)),
    ]
    axes[0].bar(count_labels, count_values, color=["#4c78a8", "#e45756"])
    axes[0].set_title("Hybrid Reranking Effect Counts")
    axes[0].set_ylabel("Count")

    share_labels = ["In history refs", "Cites training"]
    share_values = [
        float(value_lookup.get("feature_nonzero_share::candidate_in_history_references", 0.0)),
        float(value_lookup.get("feature_nonzero_share::candidate_cites_training_work", 0.0)),
    ]
    axes[1].bar(share_labels, share_values, color=["#72b7b2", "#54a24b"])
    axes[1].set_title("Average Activation of Binary Citation Features")
    axes[1].set_ylabel("Share of reranked candidates")
    axes[1].set_ylim(0, 1)

    fig.suptitle("Hybrid Citation-Aware Reranker Diagnostics")
    return _save_figure(output_path)


def _write_manifest(figures_dir: Path) -> Path:
    manifest_path = figures_dir / "figures_manifest.md"
    lines = [
        "# Figures Manifest",
        "",
        "- `figure_1_model_comparison_all_metrics.png`: grouped aggregate comparison across all seven reported metrics. Supports Chapter 4 overall model comparison.",
        "- `figure_2_topk_precision_recall_ndcg.png`: compact @5 vs @10 view for precision, recall, and nDCG across all models. Supports Chapter 4 metric-specific interpretation.",
        "- `figure_3_per_instance_ndcg10_distribution.png`: per-instance nDCG@10 distribution by model. Supports Chapter 4 robustness and spread analysis.",
        "- `figure_4_model_win_counts.png`: total pairwise per-instance nDCG@10 win counts by model. Supports Chapter 4 and Chapter 5 discussion of consistency across users.",
        "- `figure_5_hybrid_vs_dense_gain_distribution.png`: per-instance hybrid minus dense nDCG@10 gain distribution. Supports Chapter 4 hybrid gain analysis and Chapter 5 interpretation of reranking value.",
        "- `figure_6_hybrid_feature_diagnostics.png`: compact summary of hybrid reranker diagnostic counts and binary citation-feature activation. Supports Chapter 4 hybrid analysis and viva explanation.",
    ]
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("generate_result_figures")
    settings = get_settings()
    path_info = get_default_results_paths(settings)

    figures_dir = args.figures_dir or path_info["figures_dir"]
    final_dir = args.final_dir or path_info["final_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    aggregate_frame, per_instance_frame, win_loss_frame = _load_or_build_inputs(settings, final_dir)
    diagnostics_path = path_info["hybrid_diagnostics_path"]
    if not diagnostics_path.exists():
        logger.error("Hybrid diagnostics file not found: %s", diagnostics_path)
        return 1

    figure_paths = [
        _figure_1_all_metrics(aggregate_frame, figures_dir / "figure_1_model_comparison_all_metrics.png"),
        _figure_2_topk_focus(aggregate_frame, figures_dir / "figure_2_topk_precision_recall_ndcg.png"),
        _figure_3_ndcg_distribution(per_instance_frame, figures_dir / "figure_3_per_instance_ndcg10_distribution.png"),
        _figure_4_win_counts(win_loss_frame, figures_dir / "figure_4_model_win_counts.png"),
        _figure_5_hybrid_gain_distribution(per_instance_frame, figures_dir / "figure_5_hybrid_vs_dense_gain_distribution.png"),
        _figure_6_hybrid_diagnostics(diagnostics_path, figures_dir / "figure_6_hybrid_feature_diagnostics.png"),
    ]
    manifest_path = _write_manifest(figures_dir)

    logger.info("Generated %s dissertation figures in %s", len(figure_paths), figures_dir)
    print("Figure generation succeeded.")
    for figure_path in figure_paths:
        print(figure_path)
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

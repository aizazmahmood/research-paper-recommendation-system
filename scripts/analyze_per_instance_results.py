#!/usr/bin/env python3
"""Analyze per-instance results across the frozen four-model comparison."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.final_results_utils import (
    MODEL_SPECS,
    build_markdown_table,
    build_pairwise_win_loss_frame,
    build_per_instance_comparison_frame,
    get_default_results_paths,
    load_model_result_bundles,
)
from recommender_system.logging_utils import configure_logging, get_logger


PAIRWISE_TEST_PAIRS = [
    ("tfidf", "popularity"),
    ("dense_semantic", "tfidf"),
    ("hybrid_citation_reranker", "dense_semantic"),
    ("hybrid_citation_reranker", "tfidf"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate per-instance comparison summaries for the frozen four-model evaluation set."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _write_markdown(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return path


def _render_gain_summary(
    per_instance_frame: pd.DataFrame,
    win_loss_frame: pd.DataFrame,
) -> str:
    best_counts = (
        per_instance_frame["best_model_on_ndcg_at_10"]
        .value_counts()
        .rename_axis("model_name")
        .reset_index(name="instance_count")
    )

    def _row(model_a: str, model_b: str) -> dict[str, Any]:
        row = win_loss_frame.loc[
            (win_loss_frame["metric_name"] == "ndcg_at_10")
            & (win_loss_frame["model_a"] == model_a)
            & (win_loss_frame["model_b"] == model_b)
        ]
        if not row.empty:
            return row.iloc[0].to_dict()

        reversed_row = win_loss_frame.loc[
            (win_loss_frame["metric_name"] == "ndcg_at_10")
            & (win_loss_frame["model_a"] == model_b)
            & (win_loss_frame["model_b"] == model_a)
        ]
        if reversed_row.empty:
            raise ValueError(f"Missing win/loss row for {model_a} vs {model_b}.")

        payload = reversed_row.iloc[0].to_dict()
        return {
            **payload,
            "model_a": model_a,
            "model_b": model_b,
            "model_a_wins": payload["model_b_wins"],
            "model_b_wins": payload["model_a_wins"],
            "mean_delta_a_minus_b": -float(payload["mean_delta_a_minus_b"]),
            "median_delta_a_minus_b": -float(payload["median_delta_a_minus_b"]),
        }

    tfidf_vs_pop = _row("tfidf", "popularity")
    dense_vs_tfidf = _row("dense_semantic", "tfidf")
    hybrid_vs_dense = _row("hybrid_citation_reranker", "dense_semantic")

    lines = [
        "# Per-Instance Gain Summary",
        "",
        f"- TF-IDF > popularity on nDCG@10: {int(tfidf_vs_pop['model_a_wins'])} instances; ties: {int(tfidf_vs_pop['ties'])}.",
        f"- Dense > TF-IDF on nDCG@10: {int(dense_vs_tfidf['model_a_wins'])} instances; TF-IDF > dense: {int(dense_vs_tfidf['model_b_wins'])}; ties: {int(dense_vs_tfidf['ties'])}.",
        f"- Hybrid > dense on nDCG@10: {int(hybrid_vs_dense['model_a_wins'])} instances; dense > hybrid: {int(hybrid_vs_dense['model_b_wins'])}; ties: {int(hybrid_vs_dense['ties'])}.",
        f"- Mean hybrid minus dense nDCG@10 gain: {per_instance_frame['hybrid_minus_dense_ndcg_at_10_gain'].mean():.6f}.",
        f"- Median hybrid minus dense nDCG@10 gain: {per_instance_frame['hybrid_minus_dense_ndcg_at_10_gain'].median():.6f}.",
        "",
        "## Best Model On nDCG@10 By Instance",
        "",
        build_markdown_table(best_counts),
    ]
    return "\n".join(lines)


def _run_paired_wilcoxon_tests(per_instance_frame: pd.DataFrame) -> pd.DataFrame | None:
    try:
        from scipy.stats import wilcoxon
    except ModuleNotFoundError:
        return None

    rows: list[dict[str, Any]] = []
    for model_a, model_b in PAIRWISE_TEST_PAIRS:
        deltas = (
            per_instance_frame[f"{model_a}_ndcg_at_10"] - per_instance_frame[f"{model_b}_ndcg_at_10"]
        )
        nonzero = deltas[deltas != 0]
        if nonzero.empty:
            rows.append(
                {
                    "metric_name": "ndcg_at_10",
                    "model_a": model_a,
                    "model_b": model_b,
                    "paired_instances": int(len(deltas)),
                    "nonzero_pairs": 0,
                    "mean_delta_a_minus_b": float(deltas.mean()),
                    "median_delta_a_minus_b": float(deltas.median()),
                    "wilcoxon_statistic": None,
                    "p_value": None,
                    "performed": False,
                    "notes": "All paired differences were zero.",
                }
            )
            continue

        statistic, p_value = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
        rows.append(
            {
                "metric_name": "ndcg_at_10",
                "model_a": model_a,
                "model_b": model_b,
                "paired_instances": int(len(deltas)),
                "nonzero_pairs": int(len(nonzero)),
                "mean_delta_a_minus_b": float(deltas.mean()),
                "median_delta_a_minus_b": float(deltas.median()),
                "wilcoxon_statistic": float(statistic),
                "p_value": float(p_value),
                "performed": True,
                "notes": "Wilcoxon signed-rank test on per-instance nDCG@10.",
            }
        )

    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("analyze_per_instance_results")
    settings = get_settings()
    output_dir = args.output_dir or get_default_results_paths(settings)["final_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    bundles, _temporal_summary = load_model_result_bundles(settings)
    per_instance_frame = build_per_instance_comparison_frame(bundles)
    win_loss_ndcg = build_pairwise_win_loss_frame(
        per_instance_frame,
        model_keys=[spec["key"] for spec in MODEL_SPECS],
        metric_name="ndcg_at_10",
    )
    win_loss_mrr = build_pairwise_win_loss_frame(
        per_instance_frame,
        model_keys=[spec["key"] for spec in MODEL_SPECS],
        metric_name="mrr",
    )
    win_loss_frame = pd.concat([win_loss_ndcg, win_loss_mrr], ignore_index=True)

    per_instance_csv_path = output_dir / "per_instance_model_comparison.csv"
    win_loss_csv_path = output_dir / "per_instance_win_loss_summary.csv"
    gain_summary_path = output_dir / "per_instance_gain_summary.md"
    paired_tests_csv_path = output_dir / "paired_model_tests.csv"
    paired_tests_md_path = output_dir / "paired_model_tests.md"

    per_instance_frame.to_csv(per_instance_csv_path, index=False)
    win_loss_frame.to_csv(win_loss_csv_path, index=False)
    _write_markdown(gain_summary_path, _render_gain_summary(per_instance_frame, win_loss_frame))

    paired_tests_frame = _run_paired_wilcoxon_tests(per_instance_frame)
    if paired_tests_frame is not None:
        paired_tests_frame.to_csv(paired_tests_csv_path, index=False)
        _write_markdown(
            paired_tests_md_path,
            "\n".join(
                [
                    "# Paired Model Tests",
                    "",
                    "- Test method: Wilcoxon signed-rank on per-instance nDCG@10.",
                    "",
                    build_markdown_table(paired_tests_frame),
                ]
            ),
        )
        paired_test_status = "performed"
    else:
        paired_test_status = "skipped"

    logger.info("Per-instance analysis written to %s", output_dir)
    print("Per-instance analysis export succeeded.")
    print(f"Per-instance comparison CSV: {per_instance_csv_path}")
    print(f"Win/loss summary CSV: {win_loss_csv_path}")
    print(f"Paired significance testing: {paired_test_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

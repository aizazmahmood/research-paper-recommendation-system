"""Additional dissertation evidence pack generation helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from recommender_system.citation_features import (
    CITATION_FEATURE_FIELDS,
    build_history_citation_profile,
    compute_candidate_citation_features,
)
from recommender_system.config import Settings
from recommender_system.final_results_utils import (
    METRIC_FIELDS,
    MODEL_SPECS,
    build_aggregate_metrics_frame,
    build_markdown_table,
    build_pairwise_win_loss_frame,
    build_per_instance_comparison_frame,
    coerce_existing_path,
    get_default_results_paths,
    load_model_result_bundles,
)
from recommender_system.preprocess import load_raw_work_index


MODEL_DISPLAY_MAP = {spec["key"]: spec["display_name"] for spec in MODEL_SPECS}
MODEL_ORDER = [spec["key"] for spec in MODEL_SPECS]
MODEL_COLOR_MAP = {
    "popularity": "#7f7f7f",
    "tfidf": "#1f77b4",
    "dense_semantic": "#2ca02c",
    "hybrid_citation_reranker": "#d62728",
}

EXTRA_FIGURE_SPECS = {
    "figure_7_per_instance_mrr_distribution.png": {
        "title": "Per-instance MRR distribution by model",
        "shows": "Per-instance MRR spread across the four completed models.",
        "usefulness": "Supports discussion of ranking consistency beyond aggregate MRR means.",
        "placement": "Appendix; Viva backup material",
    },
    "figure_8_per_instance_precision10_distribution.png": {
        "title": "Per-instance Precision@10 distribution by model",
        "shows": "Per-instance Precision@10 spread across all models.",
        "usefulness": "Shows how often each model retrieves relevant papers in the top ten.",
        "placement": "Appendix",
    },
    "figure_9_per_instance_recall10_distribution.png": {
        "title": "Per-instance Recall@10 distribution by model",
        "shows": "Per-instance Recall@10 spread across all models.",
        "usefulness": "Supports interpretation of deeper retrieval coverage.",
        "placement": "Appendix; Discussion chapter",
    },
    "figure_10_per_instance_ndcg5_distribution.png": {
        "title": "Per-instance nDCG@5 distribution by model",
        "shows": "Per-instance nDCG@5 spread across the four models.",
        "usefulness": "Adds shallow-rank evidence alongside the main nDCG@10 comparison.",
        "placement": "Appendix",
    },
    "figure_11_metric_cdf_ndcg10.png": {
        "title": "CDF of per-instance nDCG@10",
        "shows": "Empirical cumulative distributions of per-instance nDCG@10 for all models.",
        "usefulness": "Shows robustness of model ordering across the full instance set.",
        "placement": "Main Results chapter; Viva backup material",
    },
    "figure_12_metric_cdf_mrr.png": {
        "title": "CDF of per-instance MRR",
        "shows": "Empirical cumulative distributions of per-instance MRR for all models.",
        "usefulness": "Supports comparison of reciprocal-rank behaviour beyond means.",
        "placement": "Appendix; Discussion chapter",
    },
    "figure_13_metric_cdf_recall10.png": {
        "title": "CDF of per-instance Recall@10",
        "shows": "Empirical cumulative distributions of per-instance Recall@10 for all models.",
        "usefulness": "Helps show how often each model achieves stronger relevant-item coverage.",
        "placement": "Appendix",
    },
    "figure_14_pairwise_win_tie_loss_ndcg10.png": {
        "title": "Pairwise win/tie/loss on nDCG@10",
        "shows": "Per-instance win, tie, and loss counts for each model pair on nDCG@10.",
        "usefulness": "Supports fair pairwise comparison and robustness discussion.",
        "placement": "Main Results chapter; Viva backup material",
    },
    "figure_15_pairwise_win_tie_loss_mrr.png": {
        "title": "Pairwise win/tie/loss on MRR",
        "shows": "Per-instance win, tie, and loss counts for each model pair on MRR.",
        "usefulness": "Adds a complementary pairwise view using reciprocal-rank evidence.",
        "placement": "Appendix",
    },
    "figure_16_pairwise_delta_heatmap_ndcg10.png": {
        "title": "Average per-instance nDCG@10 deltas",
        "shows": "Heatmap of mean per-instance nDCG@10 deltas for all model pairs.",
        "usefulness": "Provides compact evidence of aggregate pairwise separation.",
        "placement": "Appendix; Viva backup material",
    },
    "figure_17_pairwise_delta_heatmap_mrr.png": {
        "title": "Average per-instance MRR deltas",
        "shows": "Heatmap of mean per-instance MRR deltas for all model pairs.",
        "usefulness": "Complements the nDCG@10 delta view with MRR evidence.",
        "placement": "Appendix",
    },
    "figure_18_hybrid_vs_dense_scatter_ndcg10.png": {
        "title": "Hybrid vs dense nDCG@10 scatter",
        "shows": "Per-instance dense semantic vs hybrid nDCG@10 scores with an equality line.",
        "usefulness": "Directly shows where the citation-aware reranker helps over dense retrieval.",
        "placement": "Main Results chapter; Viva backup material",
    },
    "figure_19_tfidf_vs_dense_scatter_ndcg10.png": {
        "title": "TF-IDF vs dense nDCG@10 scatter",
        "shows": "Per-instance TF-IDF vs dense semantic nDCG@10 scores with an equality line.",
        "usefulness": "Supports the discussion that dense does not uniformly beat sparse text.",
        "placement": "Discussion chapter; Appendix",
    },
    "figure_20_performance_by_train_profile_bin.png": {
        "title": "nDCG@10 by train profile size bin",
        "shows": "Mean nDCG@10 by model across train-profile size bins.",
        "usefulness": "Supports robustness analysis against profile sparsity.",
        "placement": "Main Results chapter; Discussion chapter",
    },
    "figure_21_performance_by_valid_relevance_bin.png": {
        "title": "nDCG@10 by valid relevance-count bin",
        "shows": "Mean nDCG@10 by model across valid relevance-count bins.",
        "usefulness": "Shows how relevance-set size changes evaluation behaviour.",
        "placement": "Discussion chapter; Appendix",
    },
    "figure_22_performance_by_candidate_count_bin.png": {
        "title": "nDCG@10 by candidate-count bin",
        "shows": "Mean nDCG@10 by model across candidate-pool size bins.",
        "usefulness": "Adds evidence on ranking robustness as the search space grows.",
        "placement": "Appendix",
    },
    "figure_23_performance_by_heldout_year.png": {
        "title": "nDCG@10 by held-out publication year",
        "shows": "Mean nDCG@10 by model for each held-out publication year.",
        "usefulness": "Supports temporal robustness discussion on the frozen split.",
        "placement": "Main Results chapter; Discussion chapter",
    },
    "figure_24_performance_by_proxy_history_year_span.png": {
        "title": "nDCG@10 by proxy-history year span",
        "shows": "Mean nDCG@10 by model across profile year-span bins.",
        "usefulness": "Shows how broader user-history coverage affects model performance.",
        "placement": "Appendix; Discussion chapter",
    },
    "figure_25_hybrid_top10_promotions_histogram.png": {
        "title": "Relevant promotions into hybrid top 10",
        "shows": "Histogram of relevant items promoted into the hybrid top ten vs dense.",
        "usefulness": "Provides interpretable evidence for the reranker's practical value.",
        "placement": "Main Results chapter; Viva backup material",
    },
    "figure_26_hybrid_rank_change_distribution.png": {
        "title": "Top-10 rank changes after reranking",
        "shows": "Distribution of how many top-ten positions changed after hybrid reranking.",
        "usefulness": "Shows that the reranker materially reorders dense retrieval outputs.",
        "placement": "Appendix",
    },
    "figure_27_hybrid_feature_activation_rates.png": {
        "title": "Hybrid citation-feature activation rates",
        "shows": "Average activation rates of the citation-aware features used in reranking.",
        "usefulness": "Helps explain which temporally safe citation signals are actually present.",
        "placement": "Discussion chapter; Viva backup material",
    },
    "figure_28_hybrid_feature_gain_scatter.png": {
        "title": "Hybrid gain vs citation-feature activation",
        "shows": "Per-instance hybrid-over-dense nDCG@10 gain against key citation-feature summaries.",
        "usefulness": "Supports interpretation of when citation-aware reranking helps.",
        "placement": "Discussion chapter; Appendix",
    },
    "figure_29_hybrid_promotions_by_feature_type.png": {
        "title": "Promoted items by citation-feature type",
        "shows": "Counts of promoted hybrid top-ten items with active citation-aware feature signals.",
        "usefulness": "Provides concrete evidence about what kinds of items the reranker promotes.",
        "placement": "Discussion chapter; Viva backup material",
    },
    "figure_30_instance_count_flow.png": {
        "title": "Experimental instance-count flow",
        "shows": "Stage-count summary from corpus size to final valid temporal instances.",
        "usefulness": "Provides a concise experimental context figure for methodology/results recap.",
        "placement": "Main Results chapter; Viva backup material",
    },
    "figure_31_train_profile_size_distribution.png": {
        "title": "Train-profile size distribution",
        "shows": "Distribution of train-profile sizes across the frozen valid instances.",
        "usefulness": "Grounds interpretation of user-profile sparsity.",
        "placement": "Appendix; Discussion chapter",
    },
    "figure_32_valid_relevance_count_distribution.png": {
        "title": "Valid relevance-count distribution",
        "shows": "Distribution of valid in-corpus relevance counts across frozen instances.",
        "usefulness": "Helps contextualise metric sensitivity to relevance-set size.",
        "placement": "Appendix",
    },
    "figure_33_candidate_count_distribution.png": {
        "title": "Candidate-count distribution",
        "shows": "Distribution of candidate-pool sizes across frozen instances.",
        "usefulness": "Documents the ranking search-space size used for fair model comparison.",
        "placement": "Appendix",
    },
    "figure_34_model_runtime_context.png": {
        "title": "Model runtime context",
        "shows": "Relative runtime context across the four models.",
        "usefulness": "Would support practical-efficiency discussion if runtime metadata existed.",
        "placement": "Appendix",
    },
    "figure_35_significance_test_summary.png": {
        "title": "Paired significance-test summary",
        "shows": "Visual summary of saved paired significance tests on per-instance nDCG@10.",
        "usefulness": "Supports claims about which pairwise differences are statistically credible.",
        "placement": "Main Results chapter; Viva backup material",
    },
}

EXTRA_TABLE_SPECS = {
    "appendix_table_1_full_model_metrics.csv": {
        "title": "Full model metrics",
        "shows": "Aggregate metrics for all four models with the shared frozen instance count.",
        "usefulness": "Provides a clean appendix copy of the final headline numbers.",
        "placement": "Appendix",
    },
    "appendix_table_2_full_model_metrics.md": {
        "title": "Full model metrics (Markdown)",
        "shows": "Markdown rendering of the full aggregate model metrics table.",
        "usefulness": "Convenient for dissertation drafting and appendix inclusion.",
        "placement": "Appendix",
    },
    "appendix_table_3_per_instance_best_model_counts.csv": {
        "title": "Per-instance best-model counts",
        "shows": "Counts of best-performing models per instance for nDCG@10, MRR, and Recall@10.",
        "usefulness": "Adds per-instance interpretation alongside aggregate means.",
        "placement": "Appendix; Discussion chapter",
    },
    "appendix_table_4_pairwise_win_tie_loss_ndcg10.csv": {
        "title": "Pairwise win/tie/loss on nDCG@10",
        "shows": "Pairwise win, tie, and loss counts for nDCG@10.",
        "usefulness": "Provides concrete pairwise evidence behind the model ordering.",
        "placement": "Appendix",
    },
    "appendix_table_5_pairwise_win_tie_loss_mrr.csv": {
        "title": "Pairwise win/tie/loss on MRR",
        "shows": "Pairwise win, tie, and loss counts for MRR.",
        "usefulness": "Provides complementary pairwise evidence using reciprocal rank.",
        "placement": "Appendix",
    },
    "appendix_table_6_subgroup_performance_train_profile_bins.csv": {
        "title": "Subgroup performance by train-profile bin",
        "shows": "Model metrics grouped by train-profile size bins.",
        "usefulness": "Supports sparsity and fairness discussion.",
        "placement": "Appendix; Discussion chapter",
    },
    "appendix_table_7_subgroup_performance_relevance_bins.csv": {
        "title": "Subgroup performance by relevance-count bin",
        "shows": "Model metrics grouped by valid relevance-count bins.",
        "usefulness": "Supports interpretation of metric behaviour across relevance densities.",
        "placement": "Appendix",
    },
    "appendix_table_8_subgroup_performance_candidate_bins.csv": {
        "title": "Subgroup performance by candidate-count bin",
        "shows": "Model metrics grouped by candidate-count bins.",
        "usefulness": "Documents robustness as the recommendation search space changes.",
        "placement": "Appendix",
    },
    "appendix_table_9_subgroup_performance_heldout_year.csv": {
        "title": "Subgroup performance by held-out year",
        "shows": "Model metrics grouped by held-out publication year.",
        "usefulness": "Adds temporal robustness evidence for the frozen split.",
        "placement": "Appendix; Discussion chapter",
    },
    "appendix_table_10_hybrid_feature_diagnostics_expanded.csv": {
        "title": "Expanded hybrid feature diagnostics",
        "shows": "Expanded citation-feature summaries, activation rates, and promotion diagnostics.",
        "usefulness": "Provides interpretable evidence for why the reranker changed rankings.",
        "placement": "Appendix; Viva backup material",
    },
    "appendix_table_11_significance_tests_full.csv": {
        "title": "Full paired significance results",
        "shows": "Saved paired significance tests for per-instance nDCG@10.",
        "usefulness": "Supports evidence-driven claims about pairwise differences.",
        "placement": "Appendix; Viva backup material",
    },
    "appendix_table_12_artifact_inventory.csv": {
        "title": "Final artifact inventory",
        "shows": "Inventory of important final dissertation artifacts, paths, and purposes.",
        "usefulness": "Helps chapter writing, appendix referencing, and viva preparation.",
        "placement": "Appendix; Viva backup material",
    },
}


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    kind: str
    path: Path
    title: str
    shows: str
    usefulness: str
    placement: str
    generated: bool
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceContext:
    aggregate_frame: pd.DataFrame
    per_instance_frame: pd.DataFrame
    win_loss_frame: pd.DataFrame
    paired_tests_frame: pd.DataFrame | None
    frozen_instances_frame: pd.DataFrame
    frozen_proxy_summary_frame: pd.DataFrame
    hybrid_summary: dict[str, Any]
    hybrid_diagnostics_frame: pd.DataFrame
    frozen_summary: dict[str, Any]
    corpus_metadata: dict[str, Any]
    preprocessed_frame: pd.DataFrame
    dense_instance_metrics_frame: pd.DataFrame
    hybrid_instance_metrics_frame: pd.DataFrame
    raw_work_index: dict[str, dict[str, Any]]
    final_dir: Path
    figures_dir: Path
    extra_final_dir: Path
    extra_figures_dir: Path


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_json_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    if isinstance(value, str) and value:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, str)]
    return []


def _coerce_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    output = frame.copy()
    for column in columns:
        if column in output.columns:
            output[column] = pd.to_numeric(output[column], errors="coerce")
    return output


def _format_interval_label(interval: pd.Interval) -> str:
    left = int(np.floor(interval.left)) + (0 if interval.closed_left else 1)
    right = int(np.floor(interval.right))
    return f"{left}+" if np.isinf(interval.right) else f"{left}-{right}"


def _build_candidate_bins(candidate_counts: pd.Series) -> pd.Series:
    qcut = pd.qcut(candidate_counts, q=4, duplicates="drop")
    label_map = {interval: _format_interval_label(interval) for interval in qcut.cat.categories}
    return qcut.cat.rename_categories(label_map).astype(str)


def _train_profile_bin(value: int) -> str:
    if value <= 2:
        return "2"
    if value == 3:
        return "3"
    if value <= 5:
        return "4-5"
    return "6+"


def _relevance_bin(value: int) -> str:
    if value <= 1:
        return "1"
    if value <= 3:
        return "2-3"
    if value <= 5:
        return "4-5"
    return "6+"


def _history_span_bin(value: int) -> str:
    if value <= 0:
        return "0"
    if value == 1:
        return "1"
    if value == 2:
        return "2"
    return "3+"


def _compute_history_year_span(train_work_ids: list[str], publication_year_map: dict[str, int]) -> int:
    years = [publication_year_map[work_id] for work_id in train_work_ids if work_id in publication_year_map]
    if not years:
        return 0
    return int(max(years) - min(years))


def _repo_root(context: EvidenceContext) -> Path:
    return context.final_dir.parent.parent


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _save_frame_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def _save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _save_markdown(frame: pd.DataFrame, path: Path, *, float_precision: int = 6) -> None:
    _save_text(build_markdown_table(frame, float_precision=float_precision), path)


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def _metric_column(model_key: str, metric_name: str) -> str:
    return f"{model_key}_{metric_name}"


def _display_name(model_key: str) -> str:
    return MODEL_DISPLAY_MAP[model_key]


def _ordered_group_values(group_column: str, values: list[Any]) -> list[Any]:
    if group_column == "train_profile_bin":
        preferred = ["2", "3", "4-5", "6+"]
        return [value for value in preferred if value in values]
    if group_column == "valid_relevance_bin":
        preferred = ["1", "2-3", "4-5", "6+"]
        return [value for value in preferred if value in values]
    if group_column == "history_year_span_bin":
        preferred = ["0", "1", "2", "3+"]
        return [value for value in preferred if value in values]
    if group_column == "heldout_year":
        return sorted(values)
    if group_column == "candidate_count_bin":
        def _sort_key(value: str) -> tuple[int, int]:
            label = str(value)
            if label.endswith("+"):
                return int(label[:-1]), 10**9
            left, _, right = label.partition("-")
            return int(left), int(right or left)

        return sorted(values, key=_sort_key)
    return sorted(values)


def load_evidence_context(settings: Settings) -> EvidenceContext:
    path_info = get_default_results_paths(settings)
    final_dir = path_info["final_dir"]
    figures_dir = path_info["figures_dir"]
    extra_final_dir = final_dir / "extra"
    extra_figures_dir = figures_dir / "extra"
    extra_final_dir.mkdir(parents=True, exist_ok=True)
    extra_figures_dir.mkdir(parents=True, exist_ok=True)

    aggregate_path = final_dir / "final_model_metrics.csv"
    per_instance_path = final_dir / "per_instance_model_comparison.csv"
    win_loss_path = final_dir / "per_instance_win_loss_summary.csv"
    paired_tests_path = final_dir / "paired_model_tests.csv"

    if aggregate_path.exists() and per_instance_path.exists() and win_loss_path.exists():
        aggregate_frame = _read_csv(aggregate_path)
        per_instance_frame = _read_csv(per_instance_path)
        win_loss_frame = _read_csv(win_loss_path)
    else:
        bundles, _ = load_model_result_bundles(settings)
        aggregate_frame = build_aggregate_metrics_frame(bundles)
        per_instance_frame = build_per_instance_comparison_frame(bundles)
        win_loss_frame = pd.concat(
            [
                build_pairwise_win_loss_frame(
                    per_instance_frame,
                    model_keys=MODEL_ORDER,
                    metric_name="ndcg_at_10",
                ),
                build_pairwise_win_loss_frame(
                    per_instance_frame,
                    model_keys=MODEL_ORDER,
                    metric_name="mrr",
                ),
            ],
            ignore_index=True,
        )

    paired_tests_frame = _read_csv(paired_tests_path) if paired_tests_path.exists() else None
    hybrid_summary = _load_json(path_info["results_dir"] / "openalex_hybrid_reranker_v1_summary.json")
    hybrid_diagnostics_frame = _read_csv(
        path_info["results_dir"] / "openalex_hybrid_reranker_v1_feature_diagnostics.csv"
    )
    frozen_summary = _load_json(path_info["results_dir"] / "openalex_temporal_eval_v1_frozen_summary.json")
    frozen_instances_frame = _read_csv(
        path_info["results_dir"] / "openalex_temporal_eval_v1_frozen_instances.csv"
    )
    frozen_proxy_summary_frame = _read_csv(
        path_info["results_dir"] / "openalex_temporal_eval_v1_frozen_proxy_user_summary.csv"
    )
    dense_instance_metrics_frame = _read_csv(
        path_info["results_dir"] / "openalex_dense_baseline_v1_instance_metrics.csv"
    )
    hybrid_instance_metrics_frame = _read_csv(
        path_info["results_dir"] / "openalex_hybrid_reranker_v1_instance_metrics.csv"
    )

    corpus_metadata_path = coerce_existing_path(hybrid_summary["corpus_metadata_path"])
    preprocessed_path = coerce_existing_path(hybrid_summary["preprocessed_path"])
    corpus_metadata = _load_json(corpus_metadata_path)
    preprocessed_frame = _read_csv(preprocessed_path)
    raw_page_paths = [coerce_existing_path(path_string) for path_string in corpus_metadata["raw_page_paths"]]
    raw_work_index = load_raw_work_index(raw_page_paths)

    numeric_columns = [
        "train_work_count",
        "valid_relevant_count",
        "candidate_count",
        *[f"{model_key}_{metric_name}" for model_key in MODEL_ORDER for metric_name in METRIC_FIELDS],
        "hybrid_minus_dense_ndcg_at_10_gain",
        "hybrid_minus_tfidf_ndcg_at_10_gain",
        "tfidf_minus_popularity_ndcg_at_10_gain",
        "hybrid_minus_dense_mrr_gain",
        "hybrid_minus_tfidf_mrr_gain",
        "tfidf_minus_popularity_mrr_gain",
    ]
    per_instance_frame = _coerce_numeric(per_instance_frame, numeric_columns)

    publication_year_map = {
        row["work_id"]: int(row["publication_year"])
        for _, row in preprocessed_frame.iterrows()
        if pd.notna(row.get("publication_year"))
    }

    frozen_instances_frame["instance_key"] = (
        frozen_instances_frame["proxy_user_id"].astype(str)
        + "::"
        + frozen_instances_frame["heldout_work_id"].astype(str)
    )
    frozen_instances_frame["train_work_ids_list"] = frozen_instances_frame["train_work_ids"].map(
        _parse_json_list
    )
    frozen_instances_frame["valid_relevant_work_ids_list"] = frozen_instances_frame[
        "valid_relevant_work_ids"
    ].map(_parse_json_list)
    frozen_instances_frame["candidate_work_ids_list"] = frozen_instances_frame["candidate_work_ids"].map(
        _parse_json_list
    )
    frozen_instances_frame["heldout_year"] = (
        frozen_instances_frame["heldout_publication_date"].astype(str).str[:4].astype(int)
    )
    frozen_instances_frame["history_year_span"] = frozen_instances_frame["train_work_ids_list"].map(
        lambda work_ids: _compute_history_year_span(work_ids, publication_year_map)
    )

    for frame in [dense_instance_metrics_frame, hybrid_instance_metrics_frame]:
        frame["instance_key"] = (
            frame["proxy_user_id"].astype(str) + "::" + frame["heldout_work_id"].astype(str)
        )
        frame["top_10_ids_list"] = frame["top_10_recommendation_ids"].map(_parse_json_list)

    dense_top10_frame = dense_instance_metrics_frame[["instance_key", "top_10_ids_list"]].rename(
        columns={"top_10_ids_list": "dense_top_10_ids_list"}
    )
    hybrid_top10_frame = hybrid_instance_metrics_frame[["instance_key", "top_10_ids_list"]].rename(
        columns={"top_10_ids_list": "hybrid_top_10_ids_list"}
    )

    per_instance_frame = (
        per_instance_frame.merge(
            frozen_instances_frame[
                [
                    "instance_key",
                    "heldout_publication_date",
                    "heldout_year",
                    "distinct_years_in_profile",
                    "history_year_span",
                    "train_work_ids_list",
                    "valid_relevant_work_ids_list",
                ]
            ],
            on="instance_key",
            how="left",
        )
        .merge(dense_top10_frame, on="instance_key", how="left")
        .merge(hybrid_top10_frame, on="instance_key", how="left")
    )

    per_instance_frame["train_profile_bin"] = per_instance_frame["train_work_count"].astype(int).map(
        _train_profile_bin
    )
    per_instance_frame["valid_relevance_bin"] = per_instance_frame["valid_relevant_count"].astype(int).map(
        _relevance_bin
    )
    per_instance_frame["candidate_count_bin"] = _build_candidate_bins(
        per_instance_frame["candidate_count"].astype(float)
    )
    per_instance_frame["history_year_span_bin"] = per_instance_frame["history_year_span"].astype(int).map(
        _history_span_bin
    )

    return EvidenceContext(
        aggregate_frame=aggregate_frame,
        per_instance_frame=per_instance_frame,
        win_loss_frame=win_loss_frame,
        paired_tests_frame=paired_tests_frame,
        frozen_instances_frame=frozen_instances_frame,
        frozen_proxy_summary_frame=frozen_proxy_summary_frame,
        hybrid_summary=hybrid_summary,
        hybrid_diagnostics_frame=hybrid_diagnostics_frame,
        frozen_summary=frozen_summary,
        corpus_metadata=corpus_metadata,
        preprocessed_frame=preprocessed_frame,
        dense_instance_metrics_frame=dense_instance_metrics_frame,
        hybrid_instance_metrics_frame=hybrid_instance_metrics_frame,
        raw_work_index=raw_work_index,
        final_dir=final_dir,
        figures_dir=figures_dir,
        extra_final_dir=extra_final_dir,
        extra_figures_dir=extra_figures_dir,
    )


def build_best_model_counts_table(context: EvidenceContext) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for metric_name in ["ndcg_at_10", "mrr", "recall_at_10"]:
        labels: list[str] = []
        for _, row in context.per_instance_frame.iterrows():
            metric_values = {
                spec["display_name"]: float(row[_metric_column(spec["key"], metric_name)])
                for spec in MODEL_SPECS
            }
            max_value = max(metric_values.values())
            winners = [
                display_name
                for display_name, value in metric_values.items()
                if abs(value - max_value) <= 1e-12
            ]
            labels.append(winners[0] if len(winners) == 1 else "Tie: " + " / ".join(sorted(winners)))

        counts = pd.Series(labels).value_counts()
        for best_label, count in counts.items():
            rows.append(
                {
                    "metric_name": metric_name,
                    "best_model_label": best_label,
                    "instance_count": int(count),
                }
            )

    return pd.DataFrame(rows)


def build_subgroup_performance_table(context: EvidenceContext, group_column: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped = context.per_instance_frame.groupby(group_column, dropna=False)
    for group_value, group_frame in grouped:
        for spec in MODEL_SPECS:
            rows.append(
                {
                    "group_name": group_column,
                    "group_value": group_value,
                    "instance_count": int(len(group_frame)),
                    "model_key": spec["key"],
                    "model_name": spec["display_name"],
                    "precision_at_10": float(
                        group_frame[_metric_column(spec["key"], "precision_at_10")].mean()
                    ),
                    "recall_at_10": float(group_frame[_metric_column(spec["key"], "recall_at_10")].mean()),
                    "ndcg_at_10": float(group_frame[_metric_column(spec["key"], "ndcg_at_10")].mean()),
                    "mrr": float(group_frame[_metric_column(spec["key"], "mrr")].mean()),
                }
            )
    return pd.DataFrame(rows)


def build_pairwise_delta_matrix(context: EvidenceContext, metric_name: str) -> pd.DataFrame:
    matrix = pd.DataFrame(index=MODEL_ORDER, columns=MODEL_ORDER, data=0.0)
    for model_key_a in MODEL_ORDER:
        for model_key_b in MODEL_ORDER:
            delta = (
                context.per_instance_frame[_metric_column(model_key_a, metric_name)]
                - context.per_instance_frame[_metric_column(model_key_b, metric_name)]
            )
            matrix.loc[model_key_a, model_key_b] = float(delta.mean())
    return matrix


def build_pairwise_win_tie_loss_table(context: EvidenceContext, metric_name: str) -> pd.DataFrame:
    if "metric_name" in context.win_loss_frame.columns:
        frame = context.win_loss_frame.loc[context.win_loss_frame["metric_name"] == metric_name].copy()
    else:
        frame = build_pairwise_win_loss_frame(
            context.per_instance_frame,
            model_keys=MODEL_ORDER,
            metric_name=metric_name,
        )

    frame["model_a_name"] = frame["model_a"].map(MODEL_DISPLAY_MAP)
    frame["model_b_name"] = frame["model_b"].map(MODEL_DISPLAY_MAP)
    return frame.reset_index(drop=True)


def build_hybrid_feature_frames(context: EvidenceContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_rows: list[dict[str, Any]] = []
    instance_rows: list[dict[str, Any]] = []

    for _, row in context.per_instance_frame.iterrows():
        train_work_ids = row["train_work_ids_list"] or []
        relevant_ids = set(row["valid_relevant_work_ids_list"] or [])
        dense_top10 = list(row["dense_top_10_ids_list"] or [])
        hybrid_top10 = list(row["hybrid_top_10_ids_list"] or [])
        history_profile = build_history_citation_profile(train_work_ids, context.raw_work_index)

        top10_changed_count = sum(
            1
            for dense_work_id, hybrid_work_id in zip(dense_top10, hybrid_top10, strict=False)
            if dense_work_id != hybrid_work_id
        )
        promoted_items = [work_id for work_id in hybrid_top10 if work_id not in set(dense_top10)]
        relevant_promoted_items = [work_id for work_id in promoted_items if work_id in relevant_ids]

        for rank_index, work_id in enumerate(hybrid_top10, start=1):
            features = compute_candidate_citation_features(work_id, context.raw_work_index, history_profile)
            feature_rows.append(
                {
                    "instance_key": row["instance_key"],
                    "proxy_user_id": row["proxy_user_id"],
                    "heldout_work_id": row["heldout_work_id"],
                    "work_id": work_id,
                    "hybrid_rank": rank_index,
                    "is_promoted_into_top10": int(work_id in promoted_items),
                    "is_relevant": int(work_id in relevant_ids),
                    **features,
                }
            )

        instance_rows.append(
            {
                "instance_key": row["instance_key"],
                "proxy_user_id": row["proxy_user_id"],
                "heldout_work_id": row["heldout_work_id"],
                "hybrid_minus_dense_ndcg_at_10_gain": float(row["hybrid_minus_dense_ndcg_at_10_gain"]),
                "top_10_changed_count": int(top10_changed_count),
                "relevant_promoted_into_top10_count": int(len(relevant_promoted_items)),
            }
        )

    feature_frame = pd.DataFrame(feature_rows)
    instance_feature_frame = pd.DataFrame(instance_rows)

    summary = feature_frame.groupby("instance_key").agg(
        mean_candidate_in_history_references=("candidate_in_history_references", "mean"),
        mean_candidate_history_reference_frequency=("candidate_history_reference_frequency", "mean"),
        mean_candidate_references_history_overlap_count=(
            "candidate_references_history_overlap_count",
            "mean",
        ),
        mean_candidate_references_history_overlap_jaccard=(
            "candidate_references_history_overlap_jaccard",
            "mean",
        ),
        mean_candidate_cites_training_work=("candidate_cites_training_work", "mean"),
        share_items_with_any_overlap=(
            "candidate_references_history_overlap_count",
            lambda values: float((values > 0).mean()),
        ),
        share_items_in_history_references=(
            "candidate_in_history_references",
            lambda values: float((values > 0).mean()),
        ),
        share_items_citing_training_work=(
            "candidate_cites_training_work",
            lambda values: float((values > 0).mean()),
        ),
    )

    promoted = feature_frame.loc[feature_frame["is_promoted_into_top10"] == 1]
    promoted_summary = promoted.groupby("instance_key").agg(
        promoted_item_count=("work_id", "count"),
        promoted_with_candidate_in_history_references=(
            "candidate_in_history_references",
            lambda values: int((values > 0).sum()),
        ),
        promoted_with_candidate_cites_training_work=(
            "candidate_cites_training_work",
            lambda values: int((values > 0).sum()),
        ),
        promoted_with_nonzero_overlap_count=(
            "candidate_references_history_overlap_count",
            lambda values: int((values > 0).sum()),
        ),
        promoted_with_nonzero_overlap_jaccard=(
            "candidate_references_history_overlap_jaccard",
            lambda values: int((values > 0).sum()),
        ),
    )

    instance_feature_frame = (
        instance_feature_frame.merge(summary.reset_index(), on="instance_key", how="left")
        .merge(promoted_summary.reset_index(), on="instance_key", how="left")
        .fillna(
            {
                "promoted_item_count": 0,
                "promoted_with_candidate_in_history_references": 0,
                "promoted_with_candidate_cites_training_work": 0,
                "promoted_with_nonzero_overlap_count": 0,
                "promoted_with_nonzero_overlap_jaccard": 0,
            }
        )
    )

    int_columns = [
        "promoted_item_count",
        "promoted_with_candidate_in_history_references",
        "promoted_with_candidate_cites_training_work",
        "promoted_with_nonzero_overlap_count",
        "promoted_with_nonzero_overlap_jaccard",
    ]
    for column in int_columns:
        instance_feature_frame[column] = instance_feature_frame[column].astype(int)

    return feature_frame, instance_feature_frame


def build_expanded_hybrid_diagnostics_table(
    feature_frame: pd.DataFrame,
    instance_feature_frame: pd.DataFrame,
) -> pd.DataFrame:
    promoted = feature_frame.loc[feature_frame["is_promoted_into_top10"] == 1].copy()
    positive_gain_instances = set(
        instance_feature_frame.loc[
            instance_feature_frame["hybrid_minus_dense_ndcg_at_10_gain"] > 0,
            "instance_key",
        ]
    )
    negative_gain_instances = set(
        instance_feature_frame.loc[
            instance_feature_frame["hybrid_minus_dense_ndcg_at_10_gain"] < 0,
            "instance_key",
        ]
    )

    rows: list[dict[str, Any]] = []
    for feature_name in CITATION_FEATURE_FIELDS:
        active_feature_frame = feature_frame.loc[feature_frame[feature_name] > 0]
        active_promoted = promoted.loc[promoted[feature_name] > 0]
        active_instances = set(active_feature_frame["instance_key"])

        rows.append(
            {
                "feature_name": feature_name,
                "mean_value": float(feature_frame[feature_name].mean()),
                "median_value": float(feature_frame[feature_name].median()),
                "activation_rate": float((feature_frame[feature_name] > 0).mean()),
                "promoted_item_count_with_feature": int(len(active_promoted)),
                "promoted_item_rate_with_feature": (
                    float(len(active_promoted) / len(promoted)) if len(promoted) else 0.0
                ),
                "instances_with_positive_gain_and_feature_active": int(
                    len(active_instances & positive_gain_instances)
                ),
                "instances_with_negative_gain_and_feature_active": int(
                    len(active_instances & negative_gain_instances)
                ),
            }
        )

    summary_rows = [
        {
            "feature_name": "summary_total_promoted_items",
            "mean_value": np.nan,
            "median_value": np.nan,
            "activation_rate": np.nan,
            "promoted_item_count_with_feature": int(len(promoted)),
            "promoted_item_rate_with_feature": np.nan,
            "instances_with_positive_gain_and_feature_active": int(len(positive_gain_instances)),
            "instances_with_negative_gain_and_feature_active": int(len(negative_gain_instances)),
        },
        {
            "feature_name": "summary_instances_with_top10_change",
            "mean_value": float(instance_feature_frame["top_10_changed_count"].mean()),
            "median_value": float(instance_feature_frame["top_10_changed_count"].median()),
            "activation_rate": float((instance_feature_frame["top_10_changed_count"] > 0).mean()),
            "promoted_item_count_with_feature": int(
                instance_feature_frame["relevant_promoted_into_top10_count"].sum()
            ),
            "promoted_item_rate_with_feature": float(
                (instance_feature_frame["relevant_promoted_into_top10_count"] > 0).mean()
            ),
            "instances_with_positive_gain_and_feature_active": int(len(positive_gain_instances)),
            "instances_with_negative_gain_and_feature_active": int(len(negative_gain_instances)),
        },
    ]
    return pd.DataFrame(rows + summary_rows)


def _set_axis_style(ax: plt.Axes, *, y_grid: bool = True) -> None:
    if y_grid:
        ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_metric_distribution(
    context: EvidenceContext,
    metric_name: str,
    output_path: Path,
    *,
    title: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    data = [
        context.per_instance_frame[_metric_column(model_key, metric_name)].astype(float).tolist()
        for model_key in MODEL_ORDER
    ]
    labels = [_display_name(model_key) for model_key in MODEL_ORDER]
    boxplot = ax.boxplot(data, patch_artist=True, labels=labels, showmeans=True)
    for patch, model_key in zip(boxplot["boxes"], MODEL_ORDER, strict=True):
        patch.set_facecolor(MODEL_COLOR_MAP[model_key])
        patch.set_alpha(0.65)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=15)
    _set_axis_style(ax)
    _save_figure(fig, output_path)


def _plot_metric_cdf(
    context: EvidenceContext,
    metric_name: str,
    output_path: Path,
    *,
    title: str,
    xlabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for model_key in MODEL_ORDER:
        values = np.sort(context.per_instance_frame[_metric_column(model_key, metric_name)].astype(float).values)
        cdf = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, cdf, label=_display_name(model_key), color=MODEL_COLOR_MAP[model_key], linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cumulative share of instances")
    ax.legend(frameon=False)
    _set_axis_style(ax)
    _save_figure(fig, output_path)


def _plot_pairwise_win_tie_loss(
    frame: pd.DataFrame,
    output_path: Path,
    *,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels = [
        f"{row['model_a_name']} vs {row['model_b_name']}"
        for _, row in frame.iterrows()
    ]
    y_positions = np.arange(len(labels))
    ax.barh(y_positions, frame["model_a_wins"], color="#4c78a8", label="Model A wins")
    ax.barh(
        y_positions,
        frame["ties"],
        left=frame["model_a_wins"],
        color="#bdbdbd",
        label="Ties",
    )
    ax.barh(
        y_positions,
        frame["model_b_wins"],
        left=frame["model_a_wins"] + frame["ties"],
        color="#e45756",
        label="Model B wins",
    )
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Instance count")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=3, loc="upper center")
    _set_axis_style(ax, y_grid=False)
    _save_figure(fig, output_path)


def _plot_pairwise_delta_heatmap(
    matrix: pd.DataFrame,
    output_path: Path,
    *,
    title: str,
    colorbar_label: str,
) -> None:
    display_matrix = matrix.rename(index=MODEL_DISPLAY_MAP, columns=MODEL_DISPLAY_MAP)
    values = display_matrix.values.astype(float)
    max_abs = float(np.max(np.abs(values))) if values.size else 0.0
    max_abs = max(max_abs, 1e-9)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    image = ax.imshow(values, cmap="coolwarm", vmin=-max_abs, vmax=max_abs)
    ax.set_xticks(np.arange(len(display_matrix.columns)))
    ax.set_yticks(np.arange(len(display_matrix.index)))
    ax.set_xticklabels(display_matrix.columns, rotation=30, ha="right")
    ax.set_yticklabels(display_matrix.index)
    ax.set_title(title)
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            ax.text(
                column_index,
                row_index,
                f"{values[row_index, column_index]:.3f}",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label(colorbar_label)
    _save_figure(fig, output_path)


def _plot_scatter(
    x_values: pd.Series,
    y_values: pd.Series,
    output_path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 6))
    ax.scatter(x_values, y_values, alpha=0.65, color="#4c78a8", edgecolor="none")
    min_value = float(min(x_values.min(), y_values.min()))
    max_value = float(max(x_values.max(), y_values.max()))
    ax.plot([min_value, max_value], [min_value, max_value], linestyle="--", color="black", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _set_axis_style(ax)
    _save_figure(fig, output_path)


def _plot_subgroup_metric_bars(
    subgroup_frame: pd.DataFrame,
    group_column: str,
    output_path: Path,
    *,
    title: str,
) -> None:
    group_values = _ordered_group_values(
        group_column,
        subgroup_frame["group_value"].dropna().tolist(),
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x_positions = np.arange(len(group_values))
    width = 0.18

    for index, model_key in enumerate(MODEL_ORDER):
        model_frame = subgroup_frame.loc[subgroup_frame["model_key"] == model_key]
        value_map = {
            row["group_value"]: float(row["ndcg_at_10"])
            for _, row in model_frame.iterrows()
        }
        values = [value_map.get(group_value, np.nan) for group_value in group_values]
        ax.bar(
            x_positions + (index - 1.5) * width,
            values,
            width=width,
            label=_display_name(model_key),
            color=MODEL_COLOR_MAP[model_key],
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([str(value) for value in group_values])
    ax.set_ylabel("Mean nDCG@10")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=2)
    _set_axis_style(ax)
    _save_figure(fig, output_path)


def _plot_histogram(
    values: pd.Series,
    output_path: Path,
    *,
    title: str,
    xlabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(values.astype(float), bins=min(15, max(len(values.unique()), 5)), color="#4c78a8", alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Instance count")
    _set_axis_style(ax)
    _save_figure(fig, output_path)


def _plot_hybrid_feature_activation_rates(
    context: EvidenceContext,
    output_path: Path,
) -> None:
    frame = context.hybrid_diagnostics_frame.loc[
        context.hybrid_diagnostics_frame["category"] == "feature_nonzero_share"
    ].copy()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels = frame["name"].tolist()
    values = frame["value"].astype(float).tolist()
    ax.bar(labels, values, color="#d62728", alpha=0.8)
    ax.set_title("Hybrid citation-feature activation rates")
    ax.set_ylabel("Average activation rate")
    ax.tick_params(axis="x", rotation=25)
    _set_axis_style(ax)
    _save_figure(fig, output_path)


def _plot_hybrid_feature_gain_scatter(
    instance_feature_frame: pd.DataFrame,
    output_path: Path,
) -> None:
    feature_specs = [
        ("share_items_in_history_references", "Share in history references"),
        ("mean_candidate_history_reference_frequency", "Mean history reference frequency"),
        ("share_items_with_any_overlap", "Share with any overlap"),
        ("share_items_citing_training_work", "Share citing training work"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    axes_flat = axes.flatten()
    gains = instance_feature_frame["hybrid_minus_dense_ndcg_at_10_gain"].astype(float)

    for ax, (column, label) in zip(axes_flat, feature_specs, strict=True):
        ax.scatter(instance_feature_frame[column].astype(float), gains, alpha=0.65, color="#4c78a8")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(label)
        ax.set_ylabel("Hybrid - Dense nDCG@10")
        _set_axis_style(ax)

    fig.suptitle("Hybrid gain vs citation-feature activation", y=1.02)
    fig.tight_layout()
    _save_figure(fig, output_path)


def _plot_promotions_by_feature_type(
    feature_frame: pd.DataFrame,
    output_path: Path,
) -> None:
    promoted = feature_frame.loc[feature_frame["is_promoted_into_top10"] == 1]
    feature_counts = {
        "In history refs": int((promoted["candidate_in_history_references"] > 0).sum()),
        "Cites training": int((promoted["candidate_cites_training_work"] > 0).sum()),
        "Overlap count > 0": int((promoted["candidate_references_history_overlap_count"] > 0).sum()),
        "Overlap Jaccard > 0": int(
            (promoted["candidate_references_history_overlap_jaccard"] > 0).sum()
        ),
    }
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(feature_counts.keys(), feature_counts.values(), color="#d62728", alpha=0.8)
    ax.set_title("Promoted items by citation-feature type")
    ax.set_ylabel("Promoted item count")
    ax.tick_params(axis="x", rotation=20)
    _set_axis_style(ax)
    _save_figure(fig, output_path)


def _plot_instance_count_flow(context: EvidenceContext, output_path: Path) -> None:
    count_lookup = {row["name"]: row["count"] for row in context.frozen_summary["count_rows"]}
    temporal_holdout_count = int(context.frozen_proxy_summary_frame["heldout_work_id"].notna().sum())
    stage_names = [
        "Corpus works",
        "Proxy authors considered",
        "Authors with temporal holdout",
        "Authors after eligibility filters",
        "Final valid split instances",
    ]
    stage_values = [
        int(context.corpus_metadata["unique_records_total"]),
        int(context.frozen_summary["total_proxy_authors_considered"]),
        temporal_holdout_count,
        int(count_lookup.get("with_train_work_count_ge_2", len(context.per_instance_frame))),
        int(context.frozen_summary["total_valid_split_instances"]),
    ]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    y_positions = np.arange(len(stage_names))
    ax.barh(y_positions, stage_values, color="#4c78a8", alpha=0.85)
    for y_position, value in zip(y_positions, stage_values, strict=True):
        ax.text(value, y_position, f" {value}", va="center", ha="left")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(stage_names)
    ax.set_xlabel("Count")
    ax.set_title("Experimental instance-count flow")
    _set_axis_style(ax, y_grid=False)
    _save_figure(fig, output_path)


def _plot_significance_summary(context: EvidenceContext, output_path: Path) -> None:
    if context.paired_tests_frame is None or context.paired_tests_frame.empty:
        raise ValueError("Paired significance tests are not available.")

    frame = context.paired_tests_frame.copy()
    labels = [
        f"{MODEL_DISPLAY_MAP[row['model_a']]} vs {MODEL_DISPLAY_MAP[row['model_b']]}"
        for _, row in frame.iterrows()
    ]
    values = -np.log10(frame["p_value"].astype(float))
    significant = frame["p_value"].astype(float) < 0.05

    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ["#2ca02c" if flag else "#7f7f7f" for flag in significant]
    ax.bar(labels, values, color=colors, alpha=0.85)
    ax.axhline(-np.log10(0.05), color="black", linestyle="--", linewidth=1, label="p = 0.05")
    ax.set_ylabel("-log10(p-value)")
    ax.set_title("Paired significance-test summary on nDCG@10")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(frameon=False)
    _set_axis_style(ax)
    _save_figure(fig, output_path)


def _filter_subgroup_frame(frame: pd.DataFrame, group_column: str) -> pd.DataFrame:
    filtered = frame.loc[frame["group_name"] == group_column].copy()
    column_name = {
        "train_profile_bin": "train_profile_bin",
        "valid_relevance_bin": "valid_relevance_bin",
        "candidate_count_bin": "candidate_count_bin",
        "heldout_year": "heldout_year",
    }[group_column]
    return filtered.rename(columns={"group_value": column_name}).drop(columns=["group_name"])


def _build_core_artifact_rows(context: EvidenceContext) -> list[dict[str, str]]:
    root = _repo_root(context)
    rows = [
        {
            "artifact_type": "frozen_dataset",
            "path": "results/tables/openalex_temporal_eval_v1_frozen_summary.json",
            "purpose": "Frozen temporal evaluation dataset summary and exclusion accounting.",
        },
        {
            "artifact_type": "frozen_dataset",
            "path": "results/tables/openalex_temporal_eval_v1_frozen_instances.csv",
            "purpose": "Frozen split instances used by all four models.",
        },
        {
            "artifact_type": "baseline_summary",
            "path": "results/tables/openalex_popularity_baseline_v1_summary.json",
            "purpose": "Popularity baseline aggregate evaluation summary.",
        },
        {
            "artifact_type": "baseline_summary",
            "path": "results/tables/openalex_tfidf_baseline_v1_summary.json",
            "purpose": "TF-IDF baseline aggregate evaluation summary.",
        },
        {
            "artifact_type": "baseline_summary",
            "path": "results/tables/openalex_dense_baseline_v1_summary.json",
            "purpose": "Dense semantic baseline aggregate evaluation summary.",
        },
        {
            "artifact_type": "baseline_summary",
            "path": "results/tables/openalex_hybrid_reranker_v1_summary.json",
            "purpose": "Hybrid citation-aware reranker aggregate evaluation summary.",
        },
        {
            "artifact_type": "diagnostic",
            "path": "results/tables/openalex_hybrid_reranker_v1_feature_diagnostics.csv",
            "purpose": "Core hybrid reranker diagnostic summary.",
        },
        {
            "artifact_type": "results_package",
            "path": "results/final/final_model_metrics.csv",
            "purpose": "Consolidated aggregate model metrics used in final reporting.",
        },
        {
            "artifact_type": "results_package",
            "path": "results/final/per_instance_model_comparison.csv",
            "purpose": "Per-instance comparison across the four models.",
        },
        {
            "artifact_type": "results_package",
            "path": "results/final/per_instance_win_loss_summary.csv",
            "purpose": "Pairwise per-instance win/tie/loss summary across models.",
        },
    ]
    paired_tests_path = context.final_dir / "paired_model_tests.csv"
    if paired_tests_path.exists():
        rows.append(
            {
                "artifact_type": "results_package",
                "path": _relative_path(paired_tests_path, root),
                "purpose": "Saved paired significance tests on per-instance nDCG@10.",
            }
        )
    return rows


def build_artifact_inventory_table(
    context: EvidenceContext,
    artifact_records: list[ArtifactRecord],
) -> pd.DataFrame:
    root = _repo_root(context)
    rows = _build_core_artifact_rows(context)
    for record in artifact_records:
        if not record.generated:
            continue
        rows.append(
            {
                "artifact_type": record.kind,
                "path": _relative_path(record.path, root),
                "purpose": record.usefulness,
            }
        )
    return pd.DataFrame(rows).drop_duplicates().sort_values(["artifact_type", "path"]).reset_index(drop=True)


def _write_manifest(
    context: EvidenceContext,
    figure_records: list[ArtifactRecord],
    table_records: list[ArtifactRecord],
) -> Path:
    manifest_path = context.final_dir / "evidence_expansion_manifest.md"
    root = _repo_root(context)
    lines = [
        "# Evidence Expansion Manifest",
        "",
        f"Shared frozen comparison instance count: **{len(context.per_instance_frame)}**",
        "",
        "## Figures",
        "",
        "| Artifact | Path | What It Shows | Why It Is Useful | Best Placement | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for record in figure_records:
        status = "Generated" if record.generated else f"Skipped: {record.reason}"
        lines.append(
            "| "
            + " | ".join(
                [
                    record.path.name,
                    _relative_path(record.path, root),
                    record.shows,
                    record.usefulness,
                    record.placement,
                    status,
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Appendix Tables",
            "",
            "| Artifact | Path | What It Shows | Why It Is Useful | Best Placement | Status |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for record in table_records:
        status = "Generated" if record.generated else f"Skipped: {record.reason}"
        lines.append(
            "| "
            + " | ".join(
                [
                    record.path.name,
                    _relative_path(record.path, root),
                    record.shows,
                    record.usefulness,
                    record.placement,
                    status,
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Recommended Figure Subset",
            "",
            "### Best 6 For The Main Dissertation Body",
            "- `figure_11_metric_cdf_ndcg10.png`",
            "- `figure_14_pairwise_win_tie_loss_ndcg10.png`",
            "- `figure_18_hybrid_vs_dense_scatter_ndcg10.png`",
            "- `figure_20_performance_by_train_profile_bin.png`",
            "- `figure_23_performance_by_heldout_year.png`",
            "- `figure_25_hybrid_top10_promotions_histogram.png`",
            "",
            "### Best 6 For Appendices",
            "- `figure_7_per_instance_mrr_distribution.png`",
            "- `figure_12_metric_cdf_mrr.png`",
            "- `figure_16_pairwise_delta_heatmap_ndcg10.png`",
            "- `figure_21_performance_by_valid_relevance_bin.png`",
            "- `figure_24_performance_by_proxy_history_year_span.png`",
            "- `figure_33_candidate_count_distribution.png`",
            "",
            "### Best 4 For Viva Slides",
            "- `figure_18_hybrid_vs_dense_scatter_ndcg10.png`",
            "- `figure_25_hybrid_top10_promotions_histogram.png`",
            "- `figure_29_hybrid_promotions_by_feature_type.png`",
            "- `figure_35_significance_test_summary.png`",
        ]
    )
    _save_text("\n".join(lines), manifest_path)
    return manifest_path


def _figure_record(filename: str, generated: bool, reason: str | None = None) -> ArtifactRecord:
    spec = EXTRA_FIGURE_SPECS[filename]
    return ArtifactRecord(
        kind="figure",
        path=Path("results/figures/extra") / filename,
        title=spec["title"],
        shows=spec["shows"],
        usefulness=spec["usefulness"],
        placement=spec["placement"],
        generated=generated,
        reason=reason,
    )


def _table_record(filename: str, generated: bool, reason: str | None = None) -> ArtifactRecord:
    spec = EXTRA_TABLE_SPECS[filename]
    return ArtifactRecord(
        kind="table",
        path=Path("results/final/extra") / filename,
        title=spec["title"],
        shows=spec["shows"],
        usefulness=spec["usefulness"],
        placement=spec["placement"],
        generated=generated,
        reason=reason,
    )


def generate_additional_evidence_pack(settings: Settings) -> dict[str, Any]:
    context = load_evidence_context(settings)
    shared_instance_count = int(len(context.per_instance_frame))
    aggregate_counts = context.aggregate_frame["valid_instance_count"].astype(int).unique().tolist()
    if aggregate_counts != [shared_instance_count]:
        raise ValueError("Saved model outputs do not share the same frozen instance count.")

    figure_records: list[ArtifactRecord] = []
    table_records: list[ArtifactRecord] = []

    feature_frame, instance_feature_frame = build_hybrid_feature_frames(context)

    appendix_table_1 = context.aggregate_frame.copy()
    _save_frame_csv(appendix_table_1, context.extra_final_dir / "appendix_table_1_full_model_metrics.csv")
    table_records.append(_table_record("appendix_table_1_full_model_metrics.csv", True))

    _save_markdown(
        appendix_table_1,
        context.extra_final_dir / "appendix_table_2_full_model_metrics.md",
        float_precision=6,
    )
    table_records.append(_table_record("appendix_table_2_full_model_metrics.md", True))

    appendix_table_3 = build_best_model_counts_table(context)
    _save_frame_csv(
        appendix_table_3,
        context.extra_final_dir / "appendix_table_3_per_instance_best_model_counts.csv",
    )
    table_records.append(_table_record("appendix_table_3_per_instance_best_model_counts.csv", True))

    appendix_table_4 = build_pairwise_win_tie_loss_table(context, "ndcg_at_10")
    _save_frame_csv(
        appendix_table_4,
        context.extra_final_dir / "appendix_table_4_pairwise_win_tie_loss_ndcg10.csv",
    )
    table_records.append(_table_record("appendix_table_4_pairwise_win_tie_loss_ndcg10.csv", True))

    appendix_table_5 = build_pairwise_win_tie_loss_table(context, "mrr")
    _save_frame_csv(
        appendix_table_5,
        context.extra_final_dir / "appendix_table_5_pairwise_win_tie_loss_mrr.csv",
    )
    table_records.append(_table_record("appendix_table_5_pairwise_win_tie_loss_mrr.csv", True))

    appendix_table_6 = _filter_subgroup_frame(
        build_subgroup_performance_table(context, "train_profile_bin"),
        "train_profile_bin",
    )
    _save_frame_csv(
        appendix_table_6,
        context.extra_final_dir / "appendix_table_6_subgroup_performance_train_profile_bins.csv",
    )
    table_records.append(_table_record("appendix_table_6_subgroup_performance_train_profile_bins.csv", True))

    appendix_table_7 = _filter_subgroup_frame(
        build_subgroup_performance_table(context, "valid_relevance_bin"),
        "valid_relevance_bin",
    )
    _save_frame_csv(
        appendix_table_7,
        context.extra_final_dir / "appendix_table_7_subgroup_performance_relevance_bins.csv",
    )
    table_records.append(_table_record("appendix_table_7_subgroup_performance_relevance_bins.csv", True))

    appendix_table_8 = _filter_subgroup_frame(
        build_subgroup_performance_table(context, "candidate_count_bin"),
        "candidate_count_bin",
    )
    _save_frame_csv(
        appendix_table_8,
        context.extra_final_dir / "appendix_table_8_subgroup_performance_candidate_bins.csv",
    )
    table_records.append(_table_record("appendix_table_8_subgroup_performance_candidate_bins.csv", True))

    appendix_table_9 = _filter_subgroup_frame(
        build_subgroup_performance_table(context, "heldout_year"),
        "heldout_year",
    )
    _save_frame_csv(
        appendix_table_9,
        context.extra_final_dir / "appendix_table_9_subgroup_performance_heldout_year.csv",
    )
    table_records.append(_table_record("appendix_table_9_subgroup_performance_heldout_year.csv", True))

    appendix_table_10 = build_expanded_hybrid_diagnostics_table(feature_frame, instance_feature_frame)
    _save_frame_csv(
        appendix_table_10,
        context.extra_final_dir / "appendix_table_10_hybrid_feature_diagnostics_expanded.csv",
    )
    table_records.append(_table_record("appendix_table_10_hybrid_feature_diagnostics_expanded.csv", True))

    if context.paired_tests_frame is not None and not context.paired_tests_frame.empty:
        _save_frame_csv(
            context.paired_tests_frame,
            context.extra_final_dir / "appendix_table_11_significance_tests_full.csv",
        )
        table_records.append(_table_record("appendix_table_11_significance_tests_full.csv", True))
    else:
        table_records.append(
            _table_record(
                "appendix_table_11_significance_tests_full.csv",
                False,
                "No saved paired significance tests were available.",
            )
        )

    # Metric distributions and CDFs.
    _plot_metric_distribution(
        context,
        "mrr",
        context.extra_figures_dir / "figure_7_per_instance_mrr_distribution.png",
        title="Per-instance MRR distribution by model",
        ylabel="MRR",
    )
    figure_records.append(_figure_record("figure_7_per_instance_mrr_distribution.png", True))

    _plot_metric_distribution(
        context,
        "precision_at_10",
        context.extra_figures_dir / "figure_8_per_instance_precision10_distribution.png",
        title="Per-instance Precision@10 distribution by model",
        ylabel="Precision@10",
    )
    figure_records.append(_figure_record("figure_8_per_instance_precision10_distribution.png", True))

    _plot_metric_distribution(
        context,
        "recall_at_10",
        context.extra_figures_dir / "figure_9_per_instance_recall10_distribution.png",
        title="Per-instance Recall@10 distribution by model",
        ylabel="Recall@10",
    )
    figure_records.append(_figure_record("figure_9_per_instance_recall10_distribution.png", True))

    _plot_metric_distribution(
        context,
        "ndcg_at_5",
        context.extra_figures_dir / "figure_10_per_instance_ndcg5_distribution.png",
        title="Per-instance nDCG@5 distribution by model",
        ylabel="nDCG@5",
    )
    figure_records.append(_figure_record("figure_10_per_instance_ndcg5_distribution.png", True))

    _plot_metric_cdf(
        context,
        "ndcg_at_10",
        context.extra_figures_dir / "figure_11_metric_cdf_ndcg10.png",
        title="CDF of per-instance nDCG@10",
        xlabel="nDCG@10",
    )
    figure_records.append(_figure_record("figure_11_metric_cdf_ndcg10.png", True))

    _plot_metric_cdf(
        context,
        "mrr",
        context.extra_figures_dir / "figure_12_metric_cdf_mrr.png",
        title="CDF of per-instance MRR",
        xlabel="MRR",
    )
    figure_records.append(_figure_record("figure_12_metric_cdf_mrr.png", True))

    _plot_metric_cdf(
        context,
        "recall_at_10",
        context.extra_figures_dir / "figure_13_metric_cdf_recall10.png",
        title="CDF of per-instance Recall@10",
        xlabel="Recall@10",
    )
    figure_records.append(_figure_record("figure_13_metric_cdf_recall10.png", True))

    # Pairwise evidence.
    _plot_pairwise_win_tie_loss(
        appendix_table_4,
        context.extra_figures_dir / "figure_14_pairwise_win_tie_loss_ndcg10.png",
        title="Pairwise win/tie/loss on nDCG@10",
    )
    figure_records.append(_figure_record("figure_14_pairwise_win_tie_loss_ndcg10.png", True))

    _plot_pairwise_win_tie_loss(
        appendix_table_5,
        context.extra_figures_dir / "figure_15_pairwise_win_tie_loss_mrr.png",
        title="Pairwise win/tie/loss on MRR",
    )
    figure_records.append(_figure_record("figure_15_pairwise_win_tie_loss_mrr.png", True))

    _plot_pairwise_delta_heatmap(
        build_pairwise_delta_matrix(context, "ndcg_at_10"),
        context.extra_figures_dir / "figure_16_pairwise_delta_heatmap_ndcg10.png",
        title="Average per-instance nDCG@10 deltas",
        colorbar_label="Mean delta",
    )
    figure_records.append(_figure_record("figure_16_pairwise_delta_heatmap_ndcg10.png", True))

    _plot_pairwise_delta_heatmap(
        build_pairwise_delta_matrix(context, "mrr"),
        context.extra_figures_dir / "figure_17_pairwise_delta_heatmap_mrr.png",
        title="Average per-instance MRR deltas",
        colorbar_label="Mean delta",
    )
    figure_records.append(_figure_record("figure_17_pairwise_delta_heatmap_mrr.png", True))

    _plot_scatter(
        context.per_instance_frame["dense_semantic_ndcg_at_10"],
        context.per_instance_frame["hybrid_citation_reranker_ndcg_at_10"],
        context.extra_figures_dir / "figure_18_hybrid_vs_dense_scatter_ndcg10.png",
        title="Hybrid vs dense nDCG@10",
        xlabel="Dense semantic nDCG@10",
        ylabel="Hybrid citation-aware nDCG@10",
    )
    figure_records.append(_figure_record("figure_18_hybrid_vs_dense_scatter_ndcg10.png", True))

    _plot_scatter(
        context.per_instance_frame["tfidf_ndcg_at_10"],
        context.per_instance_frame["dense_semantic_ndcg_at_10"],
        context.extra_figures_dir / "figure_19_tfidf_vs_dense_scatter_ndcg10.png",
        title="TF-IDF vs dense nDCG@10",
        xlabel="TF-IDF nDCG@10",
        ylabel="Dense semantic nDCG@10",
    )
    figure_records.append(_figure_record("figure_19_tfidf_vs_dense_scatter_ndcg10.png", True))

    # Subgroup robustness.
    _plot_subgroup_metric_bars(
        build_subgroup_performance_table(context, "train_profile_bin"),
        "train_profile_bin",
        context.extra_figures_dir / "figure_20_performance_by_train_profile_bin.png",
        title="nDCG@10 by train-profile size bin",
    )
    figure_records.append(_figure_record("figure_20_performance_by_train_profile_bin.png", True))

    _plot_subgroup_metric_bars(
        build_subgroup_performance_table(context, "valid_relevance_bin"),
        "valid_relevance_bin",
        context.extra_figures_dir / "figure_21_performance_by_valid_relevance_bin.png",
        title="nDCG@10 by valid relevance-count bin",
    )
    figure_records.append(_figure_record("figure_21_performance_by_valid_relevance_bin.png", True))

    _plot_subgroup_metric_bars(
        build_subgroup_performance_table(context, "candidate_count_bin"),
        "candidate_count_bin",
        context.extra_figures_dir / "figure_22_performance_by_candidate_count_bin.png",
        title="nDCG@10 by candidate-count bin",
    )
    figure_records.append(_figure_record("figure_22_performance_by_candidate_count_bin.png", True))

    _plot_subgroup_metric_bars(
        build_subgroup_performance_table(context, "heldout_year"),
        "heldout_year",
        context.extra_figures_dir / "figure_23_performance_by_heldout_year.png",
        title="nDCG@10 by held-out publication year",
    )
    figure_records.append(_figure_record("figure_23_performance_by_heldout_year.png", True))

    _plot_subgroup_metric_bars(
        build_subgroup_performance_table(context, "history_year_span_bin"),
        "history_year_span_bin",
        context.extra_figures_dir / "figure_24_performance_by_proxy_history_year_span.png",
        title="nDCG@10 by proxy-history year span",
    )
    figure_records.append(_figure_record("figure_24_performance_by_proxy_history_year_span.png", True))

    # Hybrid-specific evidence.
    _plot_histogram(
        instance_feature_frame["relevant_promoted_into_top10_count"],
        context.extra_figures_dir / "figure_25_hybrid_top10_promotions_histogram.png",
        title="Relevant items promoted into hybrid top 10",
        xlabel="Relevant items promoted into top 10",
    )
    figure_records.append(_figure_record("figure_25_hybrid_top10_promotions_histogram.png", True))

    _plot_histogram(
        instance_feature_frame["top_10_changed_count"],
        context.extra_figures_dir / "figure_26_hybrid_rank_change_distribution.png",
        title="Top-10 position changes after reranking",
        xlabel="Changed top-10 positions",
    )
    figure_records.append(_figure_record("figure_26_hybrid_rank_change_distribution.png", True))

    _plot_hybrid_feature_activation_rates(
        context,
        context.extra_figures_dir / "figure_27_hybrid_feature_activation_rates.png",
    )
    figure_records.append(_figure_record("figure_27_hybrid_feature_activation_rates.png", True))

    _plot_hybrid_feature_gain_scatter(
        instance_feature_frame,
        context.extra_figures_dir / "figure_28_hybrid_feature_gain_scatter.png",
    )
    figure_records.append(_figure_record("figure_28_hybrid_feature_gain_scatter.png", True))

    _plot_promotions_by_feature_type(
        feature_frame,
        context.extra_figures_dir / "figure_29_hybrid_promotions_by_feature_type.png",
    )
    figure_records.append(_figure_record("figure_29_hybrid_promotions_by_feature_type.png", True))

    # Experimental context/support.
    _plot_instance_count_flow(
        context,
        context.extra_figures_dir / "figure_30_instance_count_flow.png",
    )
    figure_records.append(_figure_record("figure_30_instance_count_flow.png", True))

    _plot_histogram(
        context.per_instance_frame["train_work_count"],
        context.extra_figures_dir / "figure_31_train_profile_size_distribution.png",
        title="Train-profile size distribution",
        xlabel="Train-profile size",
    )
    figure_records.append(_figure_record("figure_31_train_profile_size_distribution.png", True))

    _plot_histogram(
        context.per_instance_frame["valid_relevant_count"],
        context.extra_figures_dir / "figure_32_valid_relevance_count_distribution.png",
        title="Valid relevance-count distribution",
        xlabel="Valid in-corpus relevance count",
    )
    figure_records.append(_figure_record("figure_32_valid_relevance_count_distribution.png", True))

    _plot_histogram(
        context.per_instance_frame["candidate_count"],
        context.extra_figures_dir / "figure_33_candidate_count_distribution.png",
        title="Candidate-count distribution",
        xlabel="Candidate count",
    )
    figure_records.append(_figure_record("figure_33_candidate_count_distribution.png", True))

    figure_records.append(
        _figure_record(
            "figure_34_model_runtime_context.png",
            False,
            "No saved runtime metadata exists in the completed model artifacts.",
        )
    )

    if context.paired_tests_frame is not None and not context.paired_tests_frame.empty:
        _plot_significance_summary(
            context,
            context.extra_figures_dir / "figure_35_significance_test_summary.png",
        )
        figure_records.append(_figure_record("figure_35_significance_test_summary.png", True))
    else:
        figure_records.append(
            _figure_record(
                "figure_35_significance_test_summary.png",
                False,
                "No saved paired significance tests were available.",
            )
        )

    artifact_inventory = build_artifact_inventory_table(context, figure_records + table_records)
    _save_frame_csv(
        artifact_inventory,
        context.extra_final_dir / "appendix_table_12_artifact_inventory.csv",
    )
    table_records.append(_table_record("appendix_table_12_artifact_inventory.csv", True))

    manifest_path = _write_manifest(context, figure_records, table_records)

    return {
        "shared_instance_count": shared_instance_count,
        "generated_figures": [
            _relative_path(_repo_root(context) / record.path, _repo_root(context))
            for record in figure_records
            if record.generated
        ],
        "skipped_figures": [
            {
                "path": _relative_path(_repo_root(context) / record.path, _repo_root(context)),
                "reason": record.reason,
            }
            for record in figure_records
            if not record.generated
        ],
        "generated_tables": [
            _relative_path(_repo_root(context) / record.path, _repo_root(context))
            for record in table_records
            if record.generated
        ],
        "skipped_tables": [
            {
                "path": _relative_path(_repo_root(context) / record.path, _repo_root(context)),
                "reason": record.reason,
            }
            for record in table_records
            if not record.generated
        ],
        "manifest_path": _relative_path(manifest_path, _repo_root(context)),
    }

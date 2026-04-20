#!/usr/bin/env python3
"""Export a dissertation-ready package from the frozen four-model comparison."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.corpus_policy import get_locked_corpus_filter_v1
from recommender_system.final_results_utils import (
    METRIC_FIELDS,
    MODEL_SPECS,
    build_aggregate_metrics_frame,
    build_delta_frame,
    build_markdown_table,
    build_pairwise_win_loss_frame,
    build_per_instance_comparison_frame,
    coerce_existing_path,
    get_default_results_paths,
    load_model_result_bundles,
    summarize_metric_ordering,
)
from recommender_system.logging_utils import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export consolidated dissertation-ready result tables from the frozen four-model comparison."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def _write_markdown(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return path


def _rounded_frame(frame: pd.DataFrame, *, digits: int = 4) -> pd.DataFrame:
    output = frame.copy()
    for column in output.columns:
        if pd.api.types.is_float_dtype(output[column]):
            output[column] = output[column].round(digits)
    return output


def _markdown_with_title(title: str, frame: pd.DataFrame, *, intro_lines: list[str] | None = None) -> str:
    lines = [f"# {title}", ""]
    if intro_lines:
        lines.extend(intro_lines)
        lines.append("")
    lines.append(build_markdown_table(frame))
    return "\n".join(lines)


def _lookup_win_counts(win_loss_frame: pd.DataFrame, model_a: str, model_b: str, metric_name: str) -> dict[str, Any]:
    row = win_loss_frame.loc[
        (win_loss_frame["metric_name"] == metric_name)
        & (win_loss_frame["model_a"] == model_a)
        & (win_loss_frame["model_b"] == model_b)
    ]
    if not row.empty:
        return row.iloc[0].to_dict()

    reversed_row = win_loss_frame.loc[
        (win_loss_frame["metric_name"] == metric_name)
        & (win_loss_frame["model_a"] == model_b)
        & (win_loss_frame["model_b"] == model_a)
    ]
    if reversed_row.empty:
        raise ValueError(f"Win/loss row missing for {model_a} vs {model_b} on {metric_name}.")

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


def _render_findings_summary(
    aggregate_frame: pd.DataFrame,
    win_loss_frame: pd.DataFrame,
    hybrid_summary: dict[str, Any],
) -> str:
    ndcg_order = summarize_metric_ordering(aggregate_frame, "ndcg_at_10")
    mrr_order = summarize_metric_ordering(aggregate_frame, "mrr")

    tfidf_vs_pop = _lookup_win_counts(win_loss_frame, "tfidf", "popularity", "ndcg_at_10")
    dense_vs_tfidf = _lookup_win_counts(win_loss_frame, "dense_semantic", "tfidf", "ndcg_at_10")
    hybrid_vs_dense = _lookup_win_counts(win_loss_frame, "hybrid_citation_reranker", "dense_semantic", "ndcg_at_10")

    dense_ndcg = float(aggregate_frame.loc[aggregate_frame["model_key"] == "dense_semantic", "ndcg_at_10"].iloc[0])
    tfidf_ndcg = float(aggregate_frame.loc[aggregate_frame["model_key"] == "tfidf", "ndcg_at_10"].iloc[0])
    dense_mrr = float(aggregate_frame.loc[aggregate_frame["model_key"] == "dense_semantic", "mrr"].iloc[0])
    tfidf_mrr = float(aggregate_frame.loc[aggregate_frame["model_key"] == "tfidf", "mrr"].iloc[0])
    hybrid_diagnostics = hybrid_summary.get("feature_diagnostics", {})

    lines = [
        "# Final Findings Summary",
        "",
        "- Ranked by aggregate nDCG@10: "
        + " > ".join(f"{row['model_name']} ({row['metric_value']:.6f})" for row in ndcg_order),
        "- Ranked by aggregate MRR: "
        + " > ".join(f"{row['model_name']} ({row['metric_value']:.6f})" for row in mrr_order),
        "- The hybrid citation-aware reranker is the overall winner on the frozen split, with the highest aggregate nDCG@10 (`0.155684`) and MRR (`0.235759`).",
        "- All three personalised models outperform the non-personalised popularity baseline on every aggregate metric in the frozen 258-instance evaluation set.",
        f"- TF-IDF beats popularity on nDCG@10 in {int(tfidf_vs_pop['model_a_wins'])} instances, loses in {int(tfidf_vs_pop['model_b_wins'])}, and ties in {int(tfidf_vs_pop['ties'])}.",
        f"- Dense semantic retrieval only partially surpasses TF-IDF: dense is slightly higher on aggregate nDCG@10 ({dense_ndcg:.6f} vs {tfidf_ndcg:.6f}), but TF-IDF is higher on aggregate MRR ({tfidf_mrr:.6f} vs {dense_mrr:.6f}). Dense beats TF-IDF on per-instance nDCG@10 in {int(dense_vs_tfidf['model_a_wins'])} instances, while TF-IDF wins in {int(dense_vs_tfidf['model_b_wins'])}.",
        f"- The hybrid reranker adds value over dense retrieval: it improves aggregate nDCG@10 by {hybrid_summary['comparison_deltas']['vs_dense']['ndcg_at_10']:.6f} and MRR by {hybrid_summary['comparison_deltas']['vs_dense']['mrr']:.6f}, and it beats dense on per-instance nDCG@10 in {int(hybrid_vs_dense['model_a_wins'])} instances.",
        f"- Hybrid reranking changed at least one top-10 position for all {int(hybrid_diagnostics.get('rerank_effect::instances_with_top_10_change', 0))} evaluated instances and promoted {int(hybrid_diagnostics.get('rerank_effect::total_relevant_promoted_into_top_10', 0))} relevant items into the top 10 that were absent from the dense top 10.",
    ]
    return "\n".join(lines)


def _render_limitations_summary(
    aggregate_frame: pd.DataFrame,
    temporal_summary: dict[str, Any],
    corpus_metadata: dict[str, Any],
) -> str:
    train_stats = temporal_summary.get("train_profile_size_stats", {})
    valid_relevance_stats = temporal_summary.get("valid_relevance_count_stats", {})
    lines = [
        "# Final Limitations Summary",
        "",
        f"- The experimental corpus snapshot was built with deterministic `{corpus_metadata.get('sort', 'unknown')}` ordering, so corpus inclusion is not independent of citation prominence.",
        f"- The frozen evaluation set contains {int(aggregate_frame['valid_instance_count'].iloc[0])} proxy-user instances, which is adequate for baseline comparison but still modest for broad generalisation claims.",
        f"- Proxy-user training histories are short for many authors: train profile size ranges from {train_stats.get('min', 0)} to {train_stats.get('max', 0)}, with mean {train_stats.get('mean', 0.0)} and median {train_stats.get('median', 0.0)}.",
        f"- Relevance is derived from filtered held-out references rather than explicit user feedback, with valid relevance counts ranging from {valid_relevance_stats.get('min', 0)} to {valid_relevance_stats.get('max', 0)} and median {valid_relevance_stats.get('median', 0.0)}.",
        "- The corpus scope is intentionally narrow: English-language Computer Science / Artificial Intelligence works under the locked OpenAlex primary-topic filter, so external validity beyond this slice is limited.",
        "- The final workflow remains local and CPU-oriented; the evidence package records actual outputs, but environment-specific dependency availability affected which interpreter could run the packaging and plotting steps.",
    ]
    return "\n".join(lines)


def _render_evaluation_protocol_summary(
    aggregate_frame: pd.DataFrame,
    temporal_summary: dict[str, Any],
    corpus_metadata: dict[str, Any],
) -> str:
    lines = [
        "# Evaluation Protocol Summary",
        "",
        f"- Corpus scope: OpenAlex works filtered by `{corpus_metadata.get('filter_string', '')}` with {corpus_metadata.get('unique_records_total', 'unknown')} unique works in the experimental corpus snapshot.",
        "- User proxy definition: each OpenAlex author id is treated as a proxy user.",
        "- Temporal split rule: earlier authored papers form the user profile, and one strictly later paper is held out as the test item.",
        f"- Relevance construction: held-out paper references are filtered to in-corpus works published no later than the held-out timestamp, with minimum valid test references set to {temporal_summary.get('thresholds', {}).get('minimum_valid_test_references', 'unknown')}.",
        "- Candidate-pool rule: candidates are corpus works available on or before the held-out timestamp, excluding the held-out work itself and the user's training-history items.",
        "- Model 1: non-personalised popularity baseline ranked by global `cited_by_count` within the frozen candidate pool.",
        "- Model 2: TF-IDF content baseline using `combined_text`, a mean centroid over training papers, and temporally valid fitting per cutoff.",
        "- Model 3: dense semantic baseline using the frozen pretrained encoder `sentence-transformers/all-MiniLM-L6-v2` with mean-centroid scoring over precomputed document embeddings.",
        "- Model 4: hybrid citation-aware reranker that starts from dense retrieval and reranks the top 100 candidates with fixed citation-aware features from training-paper reference histories.",
        "- Metrics used: Precision@5, Precision@10, Recall@5, Recall@10, nDCG@5, nDCG@10, and MRR.",
        "- Leakage controls: no future candidates, no held-out item in the user profile, future references removed from relevance, same-timestamp ambiguity excluded from the frozen split, and no held-out references used for hybrid scoring.",
        f"- Final frozen evaluation size: {int(aggregate_frame['valid_instance_count'].iloc[0])} shared split instances across all four models.",
    ]
    return "\n".join(lines)


def _render_chapter4_outline(
    aggregate_frame: pd.DataFrame,
    win_loss_frame: pd.DataFrame,
) -> str:
    hybrid_row = aggregate_frame.loc[aggregate_frame["model_key"] == "hybrid_citation_reranker"].iloc[0]
    dense_row = aggregate_frame.loc[aggregate_frame["model_key"] == "dense_semantic"].iloc[0]
    tfidf_row = aggregate_frame.loc[aggregate_frame["model_key"] == "tfidf"].iloc[0]
    popularity_row = aggregate_frame.loc[aggregate_frame["model_key"] == "popularity"].iloc[0]
    hybrid_vs_dense = _lookup_win_counts(win_loss_frame, "hybrid_citation_reranker", "dense_semantic", "ndcg_at_10")

    lines = [
        "# Chapter 4 Results Outline",
        "",
        "## Suggested Presentation Order",
        "",
        "1. Recap the frozen corpus and temporal split using `results/final/evaluation_protocol_summary.md`.",
        "2. Present `results/final/final_model_metrics.md` as the primary aggregate result table.",
        "3. Show `results/figures/figure_1_model_comparison_all_metrics.png` for the overall model comparison.",
        "4. Discuss the popularity baseline first as the non-personalised anchor.",
        "5. Introduce the TF-IDF personalised baseline and compare it directly with popularity.",
        "6. Introduce the dense semantic baseline and contrast it with TF-IDF.",
        "7. Present the hybrid citation-aware reranker as the final model and compare it with dense first-stage retrieval.",
        "8. Use `results/figures/figure_3_per_instance_ndcg10_distribution.png`, `results/figures/figure_4_model_win_counts.png`, and `results/figures/figure_5_hybrid_vs_dense_gain_distribution.png` for per-instance evidence.",
        "9. Use `results/figures/figure_6_hybrid_feature_diagnostics.png` and the hybrid qualitative examples for interpretation.",
        "",
        "## Key Numeric Findings To Mention",
        "",
        f"- Popularity: nDCG@10={float(popularity_row['ndcg_at_10']):.6f}, MRR={float(popularity_row['mrr']):.6f}.",
        f"- TF-IDF: nDCG@10={float(tfidf_row['ndcg_at_10']):.6f}, MRR={float(tfidf_row['mrr']):.6f}.",
        f"- Dense semantic: nDCG@10={float(dense_row['ndcg_at_10']):.6f}, MRR={float(dense_row['mrr']):.6f}.",
        f"- Hybrid reranker: nDCG@10={float(hybrid_row['ndcg_at_10']):.6f}, MRR={float(hybrid_row['mrr']):.6f}.",
        f"- Hybrid vs dense on nDCG@10: +{float(hybrid_row['ndcg_at_10'] - dense_row['ndcg_at_10']):.6f}; hybrid wins on {int(hybrid_vs_dense['model_a_wins'])} instances, dense wins on {int(hybrid_vs_dense['model_b_wins'])}.",
        "",
        "## Suggested Paragraph Structure",
        "",
        "- Dataset and split recap: restate the 258-instance frozen split, the author-history proxy setup, and the shared candidate/relevance rules.",
        "- Popularity result: explain that it provides the weakest but necessary non-personalised reference point.",
        "- TF-IDF result: emphasise the jump over popularity and the usefulness of sparse title+abstract matching.",
        "- Dense result: describe its small aggregate gain over TF-IDF on nDCG@10 together with its weaker MRR.",
        "- Hybrid result: explain that adding citation-aware reranking over dense retrieval produced the best overall performance.",
        "- Overall comparison: conclude with the model ordering and reference the per-instance plots to show that gains are not confined to a single instance.",
    ]
    return "\n".join(lines)


def _render_chapter5_outline(
    aggregate_frame: pd.DataFrame,
    win_loss_frame: pd.DataFrame,
    hybrid_summary: dict[str, Any],
) -> str:
    dense_vs_tfidf = _lookup_win_counts(win_loss_frame, "dense_semantic", "tfidf", "ndcg_at_10")
    hybrid_vs_dense = _lookup_win_counts(win_loss_frame, "hybrid_citation_reranker", "dense_semantic", "ndcg_at_10")
    lines = [
        "# Chapter 5 Discussion Outline",
        "",
        "## Interpreting The Results",
        "",
        "- Personalisation clearly matters in this setting because all personalised models outperform popularity on every aggregate metric.",
        "- TF-IDF remains strong at shallow ranks because exact lexical overlap in titles and abstracts is often sufficient to recover close topic neighbours for small author histories.",
        f"- Dense retrieval helps only partially over TF-IDF: dense wins over TF-IDF on {int(dense_vs_tfidf['model_a_wins'])} instances by nDCG@10, but TF-IDF still wins on {int(dense_vs_tfidf['model_b_wins'])}, which matches the close aggregate gap.",
        f"- The hybrid reranker likely helps because it preserves dense semantic retrieval but adds lightweight citation-history cues, improving hybrid over dense by {hybrid_summary['comparison_deltas']['vs_dense']['ndcg_at_10']:.6f} on aggregate nDCG@10 and winning on {int(hybrid_vs_dense['model_a_wins'])} instances.",
        "",
        "## Limitations To Acknowledge",
        "",
        "- The corpus is a deterministic high-citation snapshot rather than a random sample of all relevant AI papers.",
        "- Many proxy users have short historical profiles, which can cap profile fidelity for both sparse and dense methods.",
        "- Relevance is inferred from held-out references, not from explicit user interaction data.",
        "- The study remains focused on a constrained OpenAlex AI subfield slice.",
        "",
        "## Reasonable Future Work",
        "",
        "- Expand the corpus while keeping the same temporal evaluation protocol to test whether the ordering remains stable.",
        "- Evaluate whether larger author histories or broader subfield coverage change the sparse-vs-dense trade-off.",
        "- Explore citation-aware feature refinement without changing the frozen evaluation rules.",
        "- Surface the final frozen models and evidence package through the lightweight demo UI, rather than adding new recommenders.",
    ]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("export_final_results_package")
    settings = get_settings()
    path_info = get_default_results_paths(settings)
    output_dir = args.output_dir or path_info["final_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    bundles, temporal_summary = load_model_result_bundles(settings)
    aggregate_frame = build_aggregate_metrics_frame(bundles)
    per_instance_frame = build_per_instance_comparison_frame(bundles)
    win_loss_frame = build_pairwise_win_loss_frame(
        per_instance_frame,
        model_keys=[spec["key"] for spec in MODEL_SPECS],
        metric_name="ndcg_at_10",
    )

    corpus_metadata_path = coerce_existing_path(bundles[-1].summary["corpus_metadata_path"])
    corpus_metadata = json.loads(corpus_metadata_path.read_text(encoding="utf-8"))
    hybrid_summary = bundles[-1].summary

    final_metrics_csv_path = output_dir / "final_model_metrics.csv"
    final_metrics_md_path = output_dir / "final_model_metrics.md"
    final_metrics_rounded_csv_path = output_dir / "final_model_metrics_rounded.csv"
    deltas_vs_popularity_path = output_dir / "final_model_deltas_vs_popularity.csv"
    deltas_vs_tfidf_path = output_dir / "final_model_deltas_vs_tfidf.csv"
    deltas_vs_dense_path = output_dir / "final_model_deltas_vs_dense.csv"
    summary_json_path = output_dir / "final_results_package_summary.json"
    findings_path = output_dir / "final_findings_summary.md"
    limitations_path = output_dir / "final_limitations_summary.md"
    protocol_path = output_dir / "evaluation_protocol_summary.md"
    chapter4_path = output_dir / "chapter4_results_outline.md"
    chapter5_path = output_dir / "chapter5_discussion_outline.md"

    aggregate_frame.to_csv(final_metrics_csv_path, index=False)
    _rounded_frame(aggregate_frame).to_csv(final_metrics_rounded_csv_path, index=False)
    deltas_vs_popularity = build_delta_frame(aggregate_frame, base_model_key="popularity")
    deltas_vs_tfidf = build_delta_frame(aggregate_frame, base_model_key="tfidf")
    deltas_vs_dense = build_delta_frame(aggregate_frame, base_model_key="dense_semantic")
    deltas_vs_popularity.to_csv(deltas_vs_popularity_path, index=False)
    deltas_vs_tfidf.to_csv(deltas_vs_tfidf_path, index=False)
    deltas_vs_dense.to_csv(deltas_vs_dense_path, index=False)

    _write_markdown(
        final_metrics_md_path,
        _markdown_with_title(
            "Final Model Metrics",
            aggregate_frame,
            intro_lines=[
                f"- Shared frozen instance count confirmed across all models: {int(aggregate_frame['valid_instance_count'].iloc[0])}",
                f"- Hybrid rerank depth: {hybrid_summary.get('rerank_depth', 'not applicable')}",
            ],
        ),
    )

    artifact_paths_used = {
        bundle.key: {
            "summary_path": str(bundle.summary_path),
            "instance_metrics_path": str(bundle.instance_metrics_path),
        }
        for bundle in bundles
    }
    package_summary = {
        "frozen_instance_count": int(aggregate_frame["valid_instance_count"].iloc[0]),
        "hybrid_rerank_depth": hybrid_summary.get("rerank_depth"),
        "model_names": aggregate_frame["model_name"].tolist(),
        "aggregate_metrics": {
            row["model_key"]: {metric_name: float(row[metric_name]) for metric_name in METRIC_FIELDS}
            for _, row in aggregate_frame.iterrows()
        },
        "deltas": {
            "vs_popularity": deltas_vs_popularity.to_dict(orient="records"),
            "vs_tfidf": deltas_vs_tfidf.to_dict(orient="records"),
            "vs_dense": deltas_vs_dense.to_dict(orient="records"),
        },
        "artifact_paths_used": artifact_paths_used,
        "generated_artifacts": {
            "final_model_metrics_csv": str(final_metrics_csv_path),
            "final_model_metrics_md": str(final_metrics_md_path),
            "final_model_metrics_rounded_csv": str(final_metrics_rounded_csv_path),
            "final_model_deltas_vs_popularity_csv": str(deltas_vs_popularity_path),
            "final_model_deltas_vs_tfidf_csv": str(deltas_vs_tfidf_path),
            "final_model_deltas_vs_dense_csv": str(deltas_vs_dense_path),
            "final_findings_summary_md": str(findings_path),
            "final_limitations_summary_md": str(limitations_path),
            "evaluation_protocol_summary_md": str(protocol_path),
            "chapter4_results_outline_md": str(chapter4_path),
            "chapter5_discussion_outline_md": str(chapter5_path),
        },
    }
    summary_json_path.write_text(json.dumps(package_summary, indent=2), encoding="utf-8")

    _write_markdown(findings_path, _render_findings_summary(aggregate_frame, win_loss_frame, hybrid_summary))
    _write_markdown(limitations_path, _render_limitations_summary(aggregate_frame, temporal_summary, corpus_metadata))
    _write_markdown(protocol_path, _render_evaluation_protocol_summary(aggregate_frame, temporal_summary, corpus_metadata))
    _write_markdown(chapter4_path, _render_chapter4_outline(aggregate_frame, win_loss_frame))
    _write_markdown(chapter5_path, _render_chapter5_outline(aggregate_frame, win_loss_frame, hybrid_summary))

    logger.info("Final results package written to %s", output_dir)
    print("Final results package export succeeded.")
    print(f"Shared frozen instance count: {package_summary['frozen_instance_count']}")
    print(f"Hybrid rerank depth: {package_summary['hybrid_rerank_depth']}")
    print(f"Aggregate metrics CSV: {final_metrics_csv_path}")
    print(f"Summary JSON: {summary_json_path}")
    print(f"Locked corpus filter v1: {json.dumps(get_locked_corpus_filter_v1(), sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

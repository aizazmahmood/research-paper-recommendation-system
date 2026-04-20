"""Lightweight hybrid rerankers for dissertation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Any

from recommender_system.citation_features import CITATION_FEATURE_FIELDS
from recommender_system.corpus_policy import DEFAULT_HYBRID_RERANK_DEPTH


HYBRID_FEATURE_DIAGNOSTIC_FIELDS = ["category", "name", "value", "notes"]


@dataclass(frozen=True, slots=True)
class HybridRerankerConfig:
    rerank_depth: int = DEFAULT_HYBRID_RERANK_DEPTH
    dense_score_weight: float = 0.60
    candidate_history_reference_frequency_weight: float = 0.15
    candidate_in_history_references_weight: float = 0.10
    candidate_references_history_overlap_jaccard_weight: float = 0.10
    candidate_cites_training_work_weight: float = 0.05

    def feature_weights(self) -> dict[str, float]:
        return {
            "dense_score": self.dense_score_weight,
            "candidate_history_reference_frequency": self.candidate_history_reference_frequency_weight,
            "candidate_in_history_references": self.candidate_in_history_references_weight,
            "candidate_references_history_overlap_jaccard": self.candidate_references_history_overlap_jaccard_weight,
            "candidate_cites_training_work": self.candidate_cites_training_work_weight,
        }


def _min_max_scale(values: list[float]) -> list[float]:
    if not values:
        return []

    min_value = min(values)
    max_value = max(values)
    if max_value == min_value:
        return [0.0 for _value in values]

    scale = max_value - min_value
    return [(value - min_value) / scale for value in values]


def rerank_dense_candidates(
    scored_candidates: list[tuple[str, float]],
    candidate_feature_map: dict[str, dict[str, float]],
    *,
    config: HybridRerankerConfig | None = None,
) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    effective_config = config or HybridRerankerConfig()
    rerank_depth = min(effective_config.rerank_depth, len(scored_candidates))
    top_pool = scored_candidates[:rerank_depth]
    remainder_pool = scored_candidates[rerank_depth:]

    rerank_rows: list[dict[str, Any]] = []
    for dense_rank_before, (work_id, dense_score) in enumerate(top_pool, start=1):
        feature_values = candidate_feature_map.get(work_id, {})
        rerank_rows.append(
            {
                "work_id": work_id,
                "dense_rank_before": dense_rank_before,
                "dense_score": float(dense_score),
                "candidate_in_history_references": float(
                    feature_values.get("candidate_in_history_references", 0.0)
                ),
                "candidate_history_reference_frequency": float(
                    feature_values.get("candidate_history_reference_frequency", 0.0)
                ),
                "candidate_references_history_overlap_count": float(
                    feature_values.get("candidate_references_history_overlap_count", 0.0)
                ),
                "candidate_references_history_overlap_jaccard": float(
                    feature_values.get("candidate_references_history_overlap_jaccard", 0.0)
                ),
                "candidate_cites_training_work": float(
                    feature_values.get("candidate_cites_training_work", 0.0)
                ),
            }
        )

    feature_weights = effective_config.feature_weights()
    for feature_name in feature_weights:
        values = [float(row.get(feature_name, 0.0)) for row in rerank_rows]
        normalized_values = _min_max_scale(values)
        normalized_field = f"{feature_name}_normalized"
        for row, normalized_value in zip(rerank_rows, normalized_values, strict=False):
            row[normalized_field] = float(normalized_value)

    for row in rerank_rows:
        row["hybrid_score"] = sum(
            float(row.get(f"{feature_name}_normalized", 0.0)) * weight
            for feature_name, weight in feature_weights.items()
        )

    rerank_rows.sort(
        key=lambda row: (
            -row["hybrid_score"],
            -row["dense_score"],
            row["dense_rank_before"],
            row["work_id"],
        )
    )

    hybrid_top_pool_ids: list[str] = []
    hybrid_rank_lookup: dict[str, int] = {}
    for hybrid_rank_after, row in enumerate(rerank_rows, start=1):
        row["hybrid_rank_after"] = hybrid_rank_after
        hybrid_top_pool_ids.append(row["work_id"])
        hybrid_rank_lookup[row["work_id"]] = hybrid_rank_after

    dense_rank_lookup = {work_id: rank for rank, (work_id, _score) in enumerate(scored_candidates, start=1)}
    remainder_ids = [work_id for work_id, _score in remainder_pool]
    final_ranked_ids = hybrid_top_pool_ids + remainder_ids

    for final_rank, work_id in enumerate(final_ranked_ids, start=1):
        if work_id in hybrid_rank_lookup:
            continue
        hybrid_rank_lookup[work_id] = final_rank

    for row in rerank_rows:
        row["hybrid_rank_after"] = hybrid_rank_lookup[row["work_id"]]
        row["dense_rank_change"] = row["dense_rank_before"] - row["hybrid_rank_after"]

    dense_top_10 = [work_id for work_id, _score in scored_candidates[:10]]
    hybrid_top_10 = final_ranked_ids[:10]
    summary = {
        "rerank_depth_used": rerank_depth,
        "top_10_changed_count": sum(
            1
            for dense_work_id, hybrid_work_id in zip(dense_top_10, hybrid_top_10, strict=False)
            if dense_work_id != hybrid_work_id
        ),
        "dense_rank_lookup": dense_rank_lookup,
        "hybrid_rank_lookup": hybrid_rank_lookup,
    }
    return final_ranked_ids, rerank_rows, summary


def build_feature_diagnostic_rows(
    rerank_feature_rows: list[dict[str, Any]],
    instance_comparison_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if rerank_feature_rows:
        for feature_name in CITATION_FEATURE_FIELDS:
            feature_values = [float(row.get(feature_name, 0.0)) for row in rerank_feature_rows]
            rows.append(
                {
                    "category": "feature_mean",
                    "name": feature_name,
                    "value": round(mean(feature_values), 6),
                    "notes": "Average raw feature value across all candidates considered inside rerank pools.",
                }
            )
            rows.append(
                {
                    "category": "feature_nonzero_share",
                    "name": feature_name,
                    "value": round(sum(1 for value in feature_values if value > 0.0) / len(feature_values), 6),
                    "notes": "Share of reranked candidates with a non-zero feature value.",
                }
            )

    if instance_comparison_rows:
        top_10_changed_counts = [int(row["top_10_changed_count"]) for row in instance_comparison_rows]
        relevant_promotions = [
            int(row["relevant_promoted_into_top_10_count"]) for row in instance_comparison_rows
        ]
        rows.extend(
            [
                {
                    "category": "rerank_effect",
                    "name": "instances_with_top_10_change",
                    "value": sum(1 for count in top_10_changed_counts if count > 0),
                    "notes": "Split instances where at least one top-10 position changed relative to dense ranking.",
                },
                {
                    "category": "rerank_effect",
                    "name": "mean_top_10_changed_count",
                    "value": round(mean(top_10_changed_counts), 6),
                    "notes": "Average number of changed positions inside the top-10 list after hybrid reranking.",
                },
                {
                    "category": "rerank_effect",
                    "name": "total_relevant_promoted_into_top_10",
                    "value": sum(relevant_promotions),
                    "notes": "Relevant items present in hybrid top-10 but absent from dense top-10.",
                },
                {
                    "category": "rerank_effect",
                    "name": "instances_with_relevant_promotion_into_top_10",
                    "value": sum(1 for count in relevant_promotions if count > 0),
                    "notes": "Split instances where hybrid reranking promoted at least one relevant item into the top-10.",
                },
            ]
        )

    return rows

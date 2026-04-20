"""Ranking metric helpers for offline Top-N evaluation."""

from __future__ import annotations

from math import log2
from statistics import mean


DEFAULT_TOPK_VALUES = (5, 10)


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not ranked_ids:
        return 0.0
    top_k = ranked_ids[:k]
    hits = sum(1 for work_id in top_k if work_id in relevant_ids)
    return hits / k


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    top_k = ranked_ids[:k]
    hits = sum(1 for work_id in top_k if work_id in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0

    dcg = 0.0
    for rank_index, work_id in enumerate(ranked_ids[:k], start=1):
        if work_id in relevant_ids:
            dcg += 1.0 / log2(rank_index + 1)

    ideal_hits = min(len(relevant_ids), k)
    if ideal_hits == 0:
        return 0.0

    idcg = sum(1.0 / log2(rank_index + 1) for rank_index in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def mean_reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    if not relevant_ids:
        return 0.0

    for rank_index, work_id in enumerate(ranked_ids, start=1):
        if work_id in relevant_ids:
            return 1.0 / rank_index
    return 0.0


def compute_binary_ranking_metrics(
    ranked_ids: list[str],
    relevant_ids: set[str],
    *,
    ks: tuple[int, ...] = DEFAULT_TOPK_VALUES,
    include_mrr: bool = True,
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"precision_at_{k}"] = round(precision_at_k(ranked_ids, relevant_ids, k), 6)
        metrics[f"recall_at_{k}"] = round(recall_at_k(ranked_ids, relevant_ids, k), 6)
        metrics[f"ndcg_at_{k}"] = round(ndcg_at_k(ranked_ids, relevant_ids, k), 6)

    if include_mrr:
        metrics["mrr"] = round(mean_reciprocal_rank(ranked_ids, relevant_ids), 6)

    return metrics


def aggregate_metric_rows(metric_rows: list[dict[str, float]], metric_fields: list[str]) -> dict[str, float]:
    if not metric_rows:
        return {field: 0.0 for field in metric_fields}

    return {
        field: round(mean(row[field] for row in metric_rows), 6)
        for field in metric_fields
    }

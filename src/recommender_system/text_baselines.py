"""Temporal-safe text baseline helpers."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any

from recommender_system.metrics import DEFAULT_TOPK_VALUES, aggregate_metric_rows, compute_binary_ranking_metrics


TFIDF_INSTANCE_METRIC_FIELDS = [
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

_TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")
ENGLISH_STOP_WORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cannot",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


@dataclass(frozen=True, slots=True)
class TfidfConfig:
    lowercase: bool = True
    stop_words: str | None = "english"
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 1
    sublinear_tf: bool = True
    norm: str = "l2"


def _parse_int(value: Any) -> int:
    if value in (None, ""):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _parse_temporal_key(publication_date_value: Any, publication_year_value: Any) -> date | None:
    if isinstance(publication_date_value, str) and publication_date_value:
        try:
            return date.fromisoformat(publication_date_value)
        except ValueError:
            pass

    publication_year = _parse_int(publication_year_value)
    if publication_year:
        return date(publication_year, 12, 31)

    return None


def _tokenize(text: str, config: TfidfConfig) -> list[str]:
    normalized_text = text.lower() if config.lowercase else text
    tokens = _TOKEN_PATTERN.findall(normalized_text)
    if config.stop_words == "english":
        tokens = [token for token in tokens if token not in ENGLISH_STOP_WORDS]
    return tokens


def build_term_counts(text: str, config: TfidfConfig) -> Counter[str]:
    tokens = _tokenize(text, config)
    features: list[str] = []
    min_n, max_n = config.ngram_range
    for n in range(min_n, max_n + 1):
        if n == 1:
            features.extend(tokens)
            continue

        for start_index in range(len(tokens) - n + 1):
            features.append(" ".join(tokens[start_index : start_index + n]))

    return Counter(features)


def build_temporal_text_work_index(
    work_index: dict[str, dict[str, Any]],
    config: TfidfConfig,
) -> dict[str, dict[str, Any]]:
    temporal_text_index: dict[str, dict[str, Any]] = {}
    for work_id, work in work_index.items():
        temporal_key = _parse_temporal_key(work.get("publication_date"), work.get("publication_year"))
        if temporal_key is None:
            continue

        term_counts = build_term_counts(work.get("combined_text") or "", config)
        temporal_text_index[work_id] = {
            **work,
            "temporal_key": temporal_key,
            "term_counts": term_counts,
            "term_presence": frozenset(term_counts.keys()),
        }

    return temporal_text_index


def evaluate_tfidf_baseline(
    temporal_instances: list[dict[str, str]],
    work_index: dict[str, dict[str, Any]],
    *,
    config: TfidfConfig | None = None,
    ks: tuple[int, ...] = DEFAULT_TOPK_VALUES,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    effective_config = config or TfidfConfig()
    temporal_text_index = build_temporal_text_work_index(work_index, effective_config)
    ordered_works = sorted(
        temporal_text_index.values(),
        key=lambda work: (work["temporal_key"], work["work_id"]),
    )

    instances_by_cutoff: dict[date, list[dict[str, str]]] = defaultdict(list)
    for instance in temporal_instances:
        cutoff = date.fromisoformat(instance["heldout_publication_date"])
        instances_by_cutoff[cutoff].append(instance)

    metric_rows: list[dict[str, Any]] = []
    current_doc_ids: list[str] = []
    current_doc_id_set: set[str] = set()
    current_df: Counter[str] = Counter()
    work_pointer = 0
    zero_profile_vector_instances = 0

    for cutoff in sorted(instances_by_cutoff):
        while work_pointer < len(ordered_works) and ordered_works[work_pointer]["temporal_key"] <= cutoff:
            work = ordered_works[work_pointer]
            current_doc_ids.append(work["work_id"])
            current_doc_id_set.add(work["work_id"])
            for term in work["term_presence"]:
                current_df[term] += 1
            work_pointer += 1

        for instance in instances_by_cutoff[cutoff]:
            heldout_work_id = instance["heldout_work_id"]
            heldout_terms = temporal_text_index.get(heldout_work_id, {}).get("term_presence", frozenset())
            fit_document_count = len(current_doc_ids) - (1 if heldout_work_id in current_doc_id_set else 0)
            idf_cache: dict[str, float] = {}

            def idf(term: str) -> float:
                cached_value = idf_cache.get(term)
                if cached_value is not None:
                    return cached_value

                adjusted_df = current_df.get(term, 0) - (1 if term in heldout_terms else 0)
                if adjusted_df < effective_config.min_df or fit_document_count <= 0:
                    idf_cache[term] = 0.0
                    return 0.0

                smooth_idf = math.log((1 + fit_document_count) / (1 + adjusted_df)) + 1.0
                idf_cache[term] = smooth_idf
                return smooth_idf

            def build_vector(work_id: str) -> dict[str, float]:
                work = temporal_text_index.get(work_id)
                if work is None:
                    return {}

                weighted_terms: dict[str, float] = {}
                squared_norm = 0.0
                for term, count in work["term_counts"].items():
                    term_idf = idf(term)
                    if term_idf <= 0.0:
                        continue

                    term_frequency = 1.0 + math.log(count) if effective_config.sublinear_tf else float(count)
                    weight = term_frequency * term_idf
                    weighted_terms[term] = weight
                    squared_norm += weight * weight

                if effective_config.norm == "l2" and squared_norm > 0.0:
                    normalization = math.sqrt(squared_norm)
                    return {
                        term: weight / normalization
                        for term, weight in weighted_terms.items()
                    }

                return weighted_terms

            train_work_ids = json.loads(instance["train_work_ids"])
            candidate_work_ids = json.loads(instance["candidate_work_ids"])
            valid_relevant_work_ids = json.loads(instance["valid_relevant_work_ids"])

            centroid: dict[str, float] = {}
            centroid_source_count = 0
            for train_work_id in train_work_ids:
                vector = build_vector(train_work_id)
                if not vector:
                    continue
                centroid_source_count += 1
                for term, weight in vector.items():
                    centroid[term] = centroid.get(term, 0.0) + weight

            if centroid_source_count > 0:
                centroid = {
                    term: weight / centroid_source_count
                    for term, weight in centroid.items()
                }
                centroid_norm = math.sqrt(sum(weight * weight for weight in centroid.values()))
                if centroid_norm > 0.0:
                    centroid = {
                        term: weight / centroid_norm
                        for term, weight in centroid.items()
                    }
                else:
                    centroid = {}

            if not centroid:
                zero_profile_vector_instances += 1

            ranked_candidates: list[tuple[str, float]] = []
            for candidate_work_id in candidate_work_ids:
                candidate_vector = build_vector(candidate_work_id)
                score = sum(
                    weight * centroid.get(term, 0.0)
                    for term, weight in candidate_vector.items()
                ) if centroid else 0.0
                ranked_candidates.append((candidate_work_id, score))

            ranked_candidates.sort(key=lambda item: (-item[1], item[0]))
            ranked_ids = [candidate_id for candidate_id, _ in ranked_candidates]
            metrics = compute_binary_ranking_metrics(
                ranked_ids,
                set(valid_relevant_work_ids),
                ks=ks,
                include_mrr=True,
            )

            metric_rows.append(
                {
                    "proxy_user_id": instance["proxy_user_id"],
                    "proxy_user_name": instance.get("proxy_user_name"),
                    "heldout_work_id": heldout_work_id,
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
        "unique_cutoff_dates": len(instances_by_cutoff),
        "temporally_safe_fit": True,
        "heldout_excluded_from_fit": True,
        "zero_profile_vector_instances": zero_profile_vector_instances,
        "tfidf_config": {
            "lowercase": effective_config.lowercase,
            "stop_words": effective_config.stop_words,
            "ngram_range": list(effective_config.ngram_range),
            "min_df": effective_config.min_df,
            "sublinear_tf": effective_config.sublinear_tf,
            "norm": effective_config.norm,
        },
    }

    return metric_rows, summary


def render_tfidf_report(summary: dict[str, Any], *, title: str) -> str:
    metrics = summary["aggregate_metrics"]
    lines = [
        f"# {title}",
        "",
        f"- Final dataset size used: {summary['evaluated_instances']}",
        "- Profile construction: mean centroid of temporally valid training-paper TF-IDF vectors",
        "- Leakage precaution: TF-IDF fitting is restricted to documents available up to each held-out cutoff, and the held-out paper is excluded from fitting",
        f"- Unique cutoff dates processed: {summary['unique_cutoff_dates']}",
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
        "- The frozen candidate pools come from a corpus snapshot built with deterministic `cited_by_count:desc` ordering.",
        "- Many proxy users still have small train profiles, which limits centroid stability.",
        "- Relevance is still derived from filtered held-out references rather than explicit user feedback.",
    ]
    return "\n".join(lines)

"""Temporally safe citation-aware features for hybrid reranking."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any


CITATION_FEATURE_FIELDS = [
    "candidate_in_history_references",
    "candidate_history_reference_frequency",
    "candidate_references_history_overlap_count",
    "candidate_references_history_overlap_jaccard",
    "candidate_cites_training_work",
]


def _extract_referenced_work_ids(raw_work: dict[str, Any] | None) -> list[str]:
    if not isinstance(raw_work, dict):
        return []

    referenced_works = raw_work.get("referenced_works")
    if not isinstance(referenced_works, list):
        return []

    unique_ids: list[str] = []
    seen: set[str] = set()
    for referenced_work_id in referenced_works:
        if not isinstance(referenced_work_id, str) or not referenced_work_id or referenced_work_id in seen:
            continue
        seen.add(referenced_work_id)
        unique_ids.append(referenced_work_id)
    return unique_ids


@dataclass(frozen=True, slots=True)
class CitationHistoryProfile:
    history_work_ids: frozenset[str]
    history_reference_set: frozenset[str]
    history_reference_frequency: dict[str, int]
    train_work_count: int


def build_history_citation_profile(
    history_work_ids: list[str],
    raw_work_index: dict[str, dict[str, Any]],
) -> CitationHistoryProfile:
    history_work_id_set = frozenset(work_id for work_id in history_work_ids if isinstance(work_id, str) and work_id)
    reference_frequency: Counter[str] = Counter()

    for work_id in history_work_id_set:
        for referenced_work_id in _extract_referenced_work_ids(raw_work_index.get(work_id)):
            reference_frequency[referenced_work_id] += 1

    return CitationHistoryProfile(
        history_work_ids=history_work_id_set,
        history_reference_set=frozenset(reference_frequency.keys()),
        history_reference_frequency=dict(reference_frequency),
        train_work_count=len(history_work_id_set),
    )


def compute_candidate_citation_features(
    candidate_work_id: str,
    raw_work_index: dict[str, dict[str, Any]],
    history_profile: CitationHistoryProfile,
) -> dict[str, float]:
    candidate_reference_ids = _extract_referenced_work_ids(raw_work_index.get(candidate_work_id))
    candidate_reference_set = set(candidate_reference_ids)
    overlap_count = len(candidate_reference_set & history_profile.history_reference_set)
    union_count = len(candidate_reference_set | history_profile.history_reference_set)

    return {
        "candidate_in_history_references": float(candidate_work_id in history_profile.history_reference_set),
        "candidate_history_reference_frequency": float(
            history_profile.history_reference_frequency.get(candidate_work_id, 0)
        ),
        "candidate_references_history_overlap_count": float(overlap_count),
        "candidate_references_history_overlap_jaccard": (
            float(overlap_count / union_count) if union_count else 0.0
        ),
        "candidate_cites_training_work": float(
            bool(candidate_reference_set & set(history_profile.history_work_ids))
        ),
    }


def build_candidate_citation_feature_map(
    candidate_work_ids: list[str],
    raw_work_index: dict[str, dict[str, Any]],
    history_profile: CitationHistoryProfile,
) -> dict[str, dict[str, float]]:
    return {
        candidate_work_id: compute_candidate_citation_features(
            candidate_work_id,
            raw_work_index,
            history_profile,
        )
        for candidate_work_id in candidate_work_ids
    }

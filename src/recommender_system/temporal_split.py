"""Temporal evaluation dataset construction for author-history proxy users."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean, median
from typing import Any

from recommender_system.corpus_policy import (
    DEFAULT_TEMPORAL_MIN_DISTINCT_YEARS,
    DEFAULT_TEMPORAL_MIN_TRAIN_PAPERS,
    DEFAULT_TEMPORAL_MIN_VALID_TEST_REFERENCES,
    DEFAULT_TEMPORAL_MIN_WORKS_PER_AUTHOR,
)


PROXY_USER_SUMMARY_FIELDS = [
    "proxy_user_id",
    "proxy_user_name",
    "usable_work_count",
    "distinct_year_count",
    "heldout_work_id",
    "heldout_publication_date",
    "heldout_time_precision",
    "heldout_timestamp_group_size",
    "train_work_count",
    "distinct_years_in_profile",
    "raw_referenced_works_count",
    "valid_relevant_count",
    "future_reference_filtered_count",
    "candidate_count",
    "is_valid_instance",
    "exclusion_reason",
]

TEMPORAL_INSTANCE_FIELDS = [
    "proxy_user_id",
    "proxy_user_name",
    "heldout_work_id",
    "heldout_publication_date",
    "heldout_time_precision",
    "train_work_ids",
    "train_work_count",
    "valid_relevant_work_ids",
    "valid_relevant_count",
    "raw_referenced_works_count",
    "future_reference_filtered_count",
    "candidate_work_ids",
    "candidate_count",
    "distinct_years_in_profile",
]

COUNT_ROW_FIELDS = ["category", "name", "count", "description"]


@dataclass(frozen=True, slots=True)
class TemporalThresholds:
    minimum_works_per_author: int = DEFAULT_TEMPORAL_MIN_WORKS_PER_AUTHOR
    minimum_distinct_years: int = DEFAULT_TEMPORAL_MIN_DISTINCT_YEARS
    minimum_valid_test_references: int = DEFAULT_TEMPORAL_MIN_VALID_TEST_REFERENCES
    minimum_training_papers: int = DEFAULT_TEMPORAL_MIN_TRAIN_PAPERS
    unseen_only: bool = True


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _parse_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_temporal_key(
    publication_date_value: Any,
    publication_year_value: Any,
) -> tuple[date | None, str | None]:
    if isinstance(publication_date_value, str) and publication_date_value:
        try:
            return date.fromisoformat(publication_date_value), "date"
        except ValueError:
            pass

    publication_year = _parse_int(publication_year_value)
    if publication_year is not None:
        return date(publication_year, 12, 31), "year_fallback"

    return None, None


def _deduplicate_preserve_order(values: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _compute_numeric_stats(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "mean": 0.0, "median": 0.0, "max": 0}

    return {
        "min": min(values),
        "mean": round(mean(values), 2),
        "median": round(median(values), 2),
        "max": max(values),
    }


def load_preprocessed_records(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_raw_work_records(raw_page_paths: list[Path]) -> list[dict[str, Any]]:
    all_records: list[dict[str, Any]] = []
    for path in raw_page_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        results = payload.get("results", [])
        if isinstance(results, list):
            all_records.extend(results)
    return all_records


def build_temporal_evaluation_dataset(
    raw_work_records: list[dict[str, Any]],
    preprocessed_records: list[dict[str, str]],
    *,
    thresholds: TemporalThresholds,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    preprocessed_by_work_id = {
        record["work_id"]: record
        for record in preprocessed_records
        if record.get("work_id")
    }

    corpus_work_index: dict[str, dict[str, Any]] = {}
    for work in raw_work_records:
        work_id = work.get("id")
        if not isinstance(work_id, str):
            continue

        preprocessed_record = preprocessed_by_work_id.get(work_id)
        if preprocessed_record is None:
            continue

        temporal_key, time_precision = _parse_temporal_key(
            preprocessed_record.get("publication_date"),
            preprocessed_record.get("publication_year"),
        )
        if temporal_key is None:
            continue

        corpus_work_index[work_id] = {
            "work_id": work_id,
            "publication_year": _parse_int(preprocessed_record.get("publication_year")),
            "publication_date": preprocessed_record.get("publication_date") or temporal_key.isoformat(),
            "temporal_key": temporal_key,
            "time_precision": time_precision,
            "eligible_for_dense": _parse_bool(preprocessed_record.get("eligible_for_dense")),
            "cited_by_count": _parse_int(preprocessed_record.get("cited_by_count")) or 0,
            "referenced_works": work.get("referenced_works") if isinstance(work.get("referenced_works"), list) else [],
        }

    ordered_corpus_works = sorted(
        corpus_work_index.values(),
        key=lambda work: (work["temporal_key"], work["work_id"]),
    )

    author_index: dict[str, dict[str, Any]] = {}
    missing_author_id_or_metadata_rows = 0
    for work in raw_work_records:
        work_id = work.get("id")
        authorships = work.get("authorships")
        if not isinstance(authorships, list):
            continue

        for authorship in authorships:
            if not isinstance(authorship, dict):
                missing_author_id_or_metadata_rows += 1
                continue

            author = authorship.get("author") or {}
            author_id = author.get("id")
            author_name = author.get("display_name") or authorship.get("raw_author_name")
            if not isinstance(author_id, str) or not author_id:
                missing_author_id_or_metadata_rows += 1
                continue

            stats = author_index.setdefault(
                author_id,
                {
                    "proxy_user_id": author_id,
                    "proxy_user_name": author_name,
                    "usable_work_ids": set(),
                },
            )
            stats["proxy_user_name"] = stats["proxy_user_name"] or author_name

            if isinstance(work_id, str) and work_id in corpus_work_index:
                stats["usable_work_ids"].add(work_id)
            else:
                missing_author_id_or_metadata_rows += 1

    proxy_user_summary_rows: list[dict[str, Any]] = []
    temporal_instances: list[dict[str, Any]] = []
    future_reference_filtered_total = 0
    same_timestamp_ambiguity_count = 0
    valid_temporal_leakage_issues = 0
    valid_same_timestamp_issues = 0
    valid_future_reference_issues = 0

    for author_id, author_stats in author_index.items():
        usable_work_ids = sorted(author_stats["usable_work_ids"])
        usable_works = [corpus_work_index[work_id] for work_id in usable_work_ids]
        usable_works.sort(key=lambda work: (work["temporal_key"], work["work_id"]))

        distinct_year_count = len(
            {
                work["publication_year"]
                for work in usable_works
                if work.get("publication_year") is not None
            }
        )
        usable_work_count = len(usable_works)

        heldout_work: dict[str, Any] | None = None
        train_works: list[dict[str, Any]] = []
        valid_relevant_work_ids: list[str] = []
        candidate_work_ids: list[str] = []
        future_reference_filtered_count = 0
        raw_referenced_works_count = 0
        heldout_timestamp_group_size = 0
        exclusion_reason = ""

        if not usable_works:
            exclusion_reason = "missing_author_id_or_metadata"
        else:
            latest_temporal_key = usable_works[-1]["temporal_key"]
            latest_timestamp_group = [
                work for work in usable_works if work["temporal_key"] == latest_temporal_key
            ]
            heldout_timestamp_group_size = len(latest_timestamp_group)

            if heldout_timestamp_group_size > 1:
                same_timestamp_ambiguity_count += 1
                exclusion_reason = "same_timestamp_ambiguity"
            elif distinct_year_count < thresholds.minimum_distinct_years:
                exclusion_reason = "insufficient_distinct_years"
            else:
                heldout_work = latest_timestamp_group[0]
                train_works = [
                    work
                    for work in usable_works
                    if work["temporal_key"] < heldout_work["temporal_key"] and work["eligible_for_dense"]
                ]

                if usable_work_count < thresholds.minimum_works_per_author or len(train_works) < thresholds.minimum_training_papers:
                    exclusion_reason = "insufficient_train_history"
                elif any(
                    train_work["temporal_key"] >= heldout_work["temporal_key"]
                    for train_work in train_works
                ):
                    exclusion_reason = "non_temporal_ordering"
                else:
                    train_work_ids = [work["work_id"] for work in train_works]
                    train_work_id_set = set(train_work_ids)
                    raw_referenced_works = heldout_work["referenced_works"]
                    raw_referenced_works_count = len(raw_referenced_works)

                    for referenced_work_id in raw_referenced_works:
                        if referenced_work_id not in corpus_work_index:
                            continue

                        referenced_work = corpus_work_index[referenced_work_id]
                        if referenced_work["temporal_key"] > heldout_work["temporal_key"]:
                            future_reference_filtered_count += 1
                            future_reference_filtered_total += 1
                            continue
                        if referenced_work_id == heldout_work["work_id"]:
                            continue
                        if thresholds.unseen_only and referenced_work_id in train_work_id_set:
                            continue

                        valid_relevant_work_ids.append(referenced_work_id)

                    valid_relevant_work_ids = _deduplicate_preserve_order(valid_relevant_work_ids)

                    candidate_work_ids = [
                        work["work_id"]
                        for work in ordered_corpus_works
                        if work["temporal_key"] <= heldout_work["temporal_key"]
                        and work["work_id"] != heldout_work["work_id"]
                        and (not thresholds.unseen_only or work["work_id"] not in train_work_id_set)
                    ]

                    if not candidate_work_ids:
                        exclusion_reason = "zero_valid_candidates"
                    elif len(valid_relevant_work_ids) == 0:
                        exclusion_reason = "zero_valid_relevance"
                    elif len(valid_relevant_work_ids) < thresholds.minimum_valid_test_references:
                        exclusion_reason = "insufficient_valid_relevance"

        train_work_ids = [work["work_id"] for work in train_works]
        distinct_years_in_profile = len(
            {
                work["publication_year"]
                for work in train_works
                if work.get("publication_year") is not None
            }
        )
        is_valid_instance = exclusion_reason == "" and heldout_work is not None

        if is_valid_instance and heldout_work is not None:
            if any(
                corpus_work_index[work_id]["temporal_key"] >= heldout_work["temporal_key"]
                for work_id in train_work_ids
            ):
                valid_temporal_leakage_issues += 1
            if heldout_timestamp_group_size > 1:
                valid_same_timestamp_issues += 1
            if any(
                corpus_work_index[work_id]["temporal_key"] > heldout_work["temporal_key"]
                for work_id in valid_relevant_work_ids
            ):
                valid_future_reference_issues += 1

            temporal_instances.append(
                {
                    "proxy_user_id": author_id,
                    "proxy_user_name": author_stats["proxy_user_name"],
                    "heldout_work_id": heldout_work["work_id"],
                    "heldout_publication_date": heldout_work["publication_date"],
                    "heldout_time_precision": heldout_work["time_precision"],
                    "train_work_ids": json.dumps(train_work_ids),
                    "train_work_count": len(train_work_ids),
                    "valid_relevant_work_ids": json.dumps(valid_relevant_work_ids),
                    "valid_relevant_count": len(valid_relevant_work_ids),
                    "raw_referenced_works_count": raw_referenced_works_count,
                    "future_reference_filtered_count": future_reference_filtered_count,
                    "candidate_work_ids": json.dumps(candidate_work_ids),
                    "candidate_count": len(candidate_work_ids),
                    "distinct_years_in_profile": distinct_years_in_profile,
                }
            )

        proxy_user_summary_rows.append(
            {
                "proxy_user_id": author_id,
                "proxy_user_name": author_stats["proxy_user_name"],
                "usable_work_count": usable_work_count,
                "distinct_year_count": distinct_year_count,
                "heldout_work_id": heldout_work["work_id"] if heldout_work else None,
                "heldout_publication_date": heldout_work["publication_date"] if heldout_work else None,
                "heldout_time_precision": heldout_work["time_precision"] if heldout_work else None,
                "heldout_timestamp_group_size": heldout_timestamp_group_size,
                "train_work_count": len(train_work_ids),
                "distinct_years_in_profile": distinct_years_in_profile,
                "raw_referenced_works_count": raw_referenced_works_count,
                "valid_relevant_count": len(valid_relevant_work_ids),
                "future_reference_filtered_count": future_reference_filtered_count,
                "candidate_count": len(candidate_work_ids),
                "is_valid_instance": is_valid_instance,
                "exclusion_reason": exclusion_reason or "valid",
            }
        )

    proxy_user_summary_rows.sort(
        key=lambda row: (
            row["is_valid_instance"],
            row["valid_relevant_count"],
            row["train_work_count"],
            row["proxy_user_id"],
        ),
        reverse=True,
    )
    temporal_instances.sort(
        key=lambda row: (row["heldout_publication_date"], row["proxy_user_id"], row["heldout_work_id"]),
        reverse=True,
    )

    count_rows: list[dict[str, Any]] = []

    def add_count_row(category: str, name: str, count: int, description: str) -> None:
        count_rows.append(
            {
                "category": category,
                "name": name,
                "count": count,
                "description": description,
            }
        )

    add_count_row(
        "threshold",
        "authors_considered",
        len(proxy_user_summary_rows),
        "Proxy authors with stable OpenAlex author ids considered for split construction.",
    )
    add_count_row(
        "threshold",
        "with_total_works_ge_3_and_distinct_years_ge_2",
        sum(
            1
            for row in proxy_user_summary_rows
            if row["usable_work_count"] >= 3 and row["distinct_year_count"] >= 2
        ),
        "Proxy authors with at least 3 usable works across at least 2 distinct years.",
    )
    add_count_row(
        "threshold",
        "with_total_works_ge_5_and_distinct_years_ge_2",
        sum(
            1
            for row in proxy_user_summary_rows
            if row["usable_work_count"] >= 5 and row["distinct_year_count"] >= 2
        ),
        "Proxy authors with at least 5 usable works across at least 2 distinct years.",
    )
    add_count_row(
        "threshold",
        "with_total_works_ge_5_and_distinct_years_ge_3",
        sum(
            1
            for row in proxy_user_summary_rows
            if row["usable_work_count"] >= 5 and row["distinct_year_count"] >= 3
        ),
        "Proxy authors with at least 5 usable works across at least 3 distinct years.",
    )
    add_count_row(
        "threshold",
        f"with_train_work_count_ge_{thresholds.minimum_training_papers}",
        sum(
            1
            for row in proxy_user_summary_rows
            if row["train_work_count"] >= thresholds.minimum_training_papers
        ),
        "Proxy authors meeting the configured minimum training-history threshold.",
    )
    add_count_row(
        "threshold",
        "with_valid_relevant_count_ge_1",
        sum(1 for row in proxy_user_summary_rows if row["valid_relevant_count"] >= 1),
        "Proxy authors with at least one valid in-corpus relevant item after filtering.",
    )
    add_count_row(
        "threshold",
        "with_valid_relevant_count_ge_3",
        sum(1 for row in proxy_user_summary_rows if row["valid_relevant_count"] >= 3),
        "Proxy authors with at least three valid in-corpus relevant items after filtering.",
    )
    add_count_row(
        "threshold",
        "final_valid_instances",
        len(temporal_instances),
        "Final frozen temporal evaluation instances that survive all validity checks.",
    )

    exclusion_reason_counts: dict[str, int] = {}
    for row in proxy_user_summary_rows:
        reason = row["exclusion_reason"]
        if reason == "valid":
            continue
        exclusion_reason_counts[reason] = exclusion_reason_counts.get(reason, 0) + 1

    for reason in [
        "non_temporal_ordering",
        "same_timestamp_ambiguity",
        "insufficient_train_history",
        "insufficient_distinct_years",
        "zero_valid_relevance",
        "zero_valid_candidates",
        "missing_author_id_or_metadata",
        "insufficient_valid_relevance",
    ]:
        add_count_row(
            "exclusion",
            reason,
            exclusion_reason_counts.get(reason, 0),
            "Proxy users removed from the final frozen evaluation dataset for this reason.",
        )

    add_count_row(
        "data_quality",
        "future_reference_filtered",
        future_reference_filtered_total,
        "Referenced works removed from relevance sets because they were published after the held-out test work.",
    )
    add_count_row(
        "data_quality",
        "missing_author_id_or_metadata",
        missing_author_id_or_metadata_rows,
        "Authorship rows skipped because the author id or joined metadata needed for a safe split was missing.",
    )

    train_profile_sizes = [row["train_work_count"] for row in temporal_instances]
    valid_relevance_sizes = [row["valid_relevant_count"] for row in temporal_instances]
    candidate_sizes = [row["candidate_count"] for row in temporal_instances]
    leakage_free = (
        valid_temporal_leakage_issues == 0
        and valid_same_timestamp_issues == 0
        and valid_future_reference_issues == 0
    )

    summary = {
        "thresholds": {
            "minimum_works_per_author": thresholds.minimum_works_per_author,
            "minimum_distinct_years": thresholds.minimum_distinct_years,
            "minimum_valid_test_references": thresholds.minimum_valid_test_references,
            "minimum_training_papers": thresholds.minimum_training_papers,
            "unseen_only": thresholds.unseen_only,
        },
        "total_proxy_authors_considered": len(proxy_user_summary_rows),
        "total_valid_split_instances": len(temporal_instances),
        "count_rows": count_rows,
        "train_profile_size_stats": _compute_numeric_stats(train_profile_sizes),
        "valid_relevance_count_stats": _compute_numeric_stats(valid_relevance_sizes),
        "candidate_count_stats": _compute_numeric_stats(candidate_sizes),
        "future_reference_filtered_count": future_reference_filtered_total,
        "same_timestamp_ambiguity_count": same_timestamp_ambiguity_count,
        "missing_author_id_or_metadata_rows": missing_author_id_or_metadata_rows,
        "surviving_instances_have_no_temporal_leakage": leakage_free,
        "surviving_validity_checks": {
            "non_temporal_ordering_issues": valid_temporal_leakage_issues,
            "same_timestamp_ambiguity_issues": valid_same_timestamp_issues,
            "future_reference_issues": valid_future_reference_issues,
        },
    }

    return proxy_user_summary_rows, temporal_instances, count_rows, summary


def write_csv_rows(rows: list[dict[str, Any]], fieldnames: list[str], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})

    return output_path


def render_temporal_report(summary: dict[str, Any], *, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"- Total proxy authors considered: {summary['total_proxy_authors_considered']}",
        f"- Total valid split instances: {summary['total_valid_split_instances']}",
        f"- Surviving instances have no temporal leakage: {summary['surviving_instances_have_no_temporal_leakage']}",
        "",
        "## Exclusion And Threshold Counts",
        "",
    ]

    for row in summary["count_rows"]:
        lines.append(f"- `{row['category']}::{row['name']}`: {row['count']}")

    lines.extend(["", "## Train Profile Size Stats", ""])
    for key, value in summary["train_profile_size_stats"].items():
        lines.append(f"- {key}: {value}")

    lines.extend(["", "## Valid Relevance Count Stats", ""])
    for key, value in summary["valid_relevance_count_stats"].items():
        lines.append(f"- {key}: {value}")

    lines.extend(["", "## Candidate Count Stats", ""])
    for key, value in summary["candidate_count_stats"].items():
        lines.append(f"- {key}: {value}")

    lines.extend(["", "## Final Validity Check", ""])
    for key, value in summary["surviving_validity_checks"].items():
        lines.append(f"- {key}: {value}")

    return "\n".join(lines)

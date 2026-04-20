"""Author-history proxy preparation helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from recommender_system.corpus_policy import (
    MIN_PROXY_CANDIDATES_3_WORKS_2_YEARS,
    MIN_PROXY_CANDIDATES_5_WORKS_3_YEARS,
    MIN_TEXT_ELIGIBLE_RECORDS_FOR_MODELLING,
)


AUTHOR_STAT_FIELDS = [
    "author_id",
    "author_name",
    "total_works_in_corpus",
    "eligible_text_works",
    "first_publication_year_in_corpus",
    "last_publication_year_in_corpus",
    "span_years_in_corpus",
    "distinct_years_in_corpus",
    "eligible_distinct_years",
]


def _parse_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def load_raw_work_records(raw_page_paths: list[Path]) -> list[dict[str, Any]]:
    all_records: list[dict[str, Any]] = []
    for path in raw_page_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        results = payload.get("results", [])
        if isinstance(results, list):
            all_records.extend(results)
    return all_records


def load_preprocessed_records(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_author_statistics(
    raw_work_records: list[dict[str, Any]],
    preprocessed_records: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    preprocessed_by_work_id = {
        record["work_id"]: record
        for record in preprocessed_records
        if record.get("work_id")
    }

    author_index: dict[str, dict[str, Any]] = {}
    authorships_total = 0
    authorships_with_author_id = 0
    works_with_authorships = 0

    for work in raw_work_records:
        work_id = work.get("id")
        publication_year = _parse_int(work.get("publication_year"))
        authorships = work.get("authorships")
        if not isinstance(authorships, list) or not authorships:
            continue

        works_with_authorships += 1
        preprocessed_record = preprocessed_by_work_id.get(work_id) if isinstance(work_id, str) else None
        is_text_eligible = (
            _parse_bool(preprocessed_record.get("eligible_for_dense")) if preprocessed_record else False
        )

        for authorship in authorships:
            authorships_total += 1
            if not isinstance(authorship, dict):
                continue

            author = authorship.get("author") or {}
            author_id = author.get("id")
            author_name = author.get("display_name") or authorship.get("raw_author_name")
            if not isinstance(author_id, str) or not author_id.strip():
                continue

            authorships_with_author_id += 1
            stats = author_index.setdefault(
                author_id,
                {
                    "author_id": author_id,
                    "author_name": author_name,
                    "all_work_ids": set(),
                    "eligible_work_ids": set(),
                    "all_years": set(),
                    "eligible_years": set(),
                },
            )
            stats["author_name"] = stats["author_name"] or author_name
            if isinstance(work_id, str):
                stats["all_work_ids"].add(work_id)
                if is_text_eligible:
                    stats["eligible_work_ids"].add(work_id)
            if publication_year is not None:
                stats["all_years"].add(publication_year)
                if is_text_eligible:
                    stats["eligible_years"].add(publication_year)

    author_rows: list[dict[str, Any]] = []
    for stats in author_index.values():
        all_years = sorted(stats["all_years"])
        eligible_years = sorted(stats["eligible_years"])
        first_year = all_years[0] if all_years else None
        last_year = all_years[-1] if all_years else None
        span_years = (last_year - first_year) if first_year is not None and last_year is not None else 0

        author_rows.append(
            {
                "author_id": stats["author_id"],
                "author_name": stats["author_name"],
                "total_works_in_corpus": len(stats["all_work_ids"]),
                "eligible_text_works": len(stats["eligible_work_ids"]),
                "first_publication_year_in_corpus": first_year,
                "last_publication_year_in_corpus": last_year,
                "span_years_in_corpus": span_years,
                "distinct_years_in_corpus": len(all_years),
                "eligible_distinct_years": len(eligible_years),
            }
        )

    author_rows.sort(
        key=lambda row: (
            row["eligible_text_works"],
            row["total_works_in_corpus"],
            row["eligible_distinct_years"],
            row["author_id"],
        ),
        reverse=True,
    )

    authors_with_ge_3_works = sum(1 for row in author_rows if row["total_works_in_corpus"] >= 3)
    authors_with_ge_5_works = sum(1 for row in author_rows if row["total_works_in_corpus"] >= 5)
    authors_with_ge_2_years = sum(1 for row in author_rows if row["distinct_years_in_corpus"] >= 2)
    authors_with_ge_3_years = sum(1 for row in author_rows if row["distinct_years_in_corpus"] >= 3)
    proxy_candidates_3_works_2_years = sum(
        1
        for row in author_rows
        if row["eligible_text_works"] >= 3 and row["eligible_distinct_years"] >= 2
    )
    proxy_candidates_5_works_2_years = sum(
        1
        for row in author_rows
        if row["eligible_text_works"] >= 5 and row["eligible_distinct_years"] >= 2
    )
    proxy_candidates_5_works_3_years = sum(
        1
        for row in author_rows
        if row["eligible_text_works"] >= 5 and row["eligible_distinct_years"] >= 3
    )

    text_eligible_record_count = sum(
        1 for record in preprocessed_records if _parse_bool(record.get("eligible_for_dense"))
    )
    summary = {
        "raw_work_records": len(raw_work_records),
        "preprocessed_records": len(preprocessed_records),
        "text_eligible_records": text_eligible_record_count,
        "works_with_authorships": works_with_authorships,
        "authorships_total": authorships_total,
        "authorships_with_author_id": authorships_with_author_id,
        "authorships_missing_author_id": authorships_total - authorships_with_author_id,
        "unique_authors": len(author_rows),
        "authors_with_ge_3_works_in_corpus": authors_with_ge_3_works,
        "authors_with_ge_5_works_in_corpus": authors_with_ge_5_works,
        "authors_with_ge_2_distinct_years_in_corpus": authors_with_ge_2_years,
        "authors_with_ge_3_distinct_years_in_corpus": authors_with_ge_3_years,
        "proxy_candidates_eligible_text_3_works_2_years": proxy_candidates_3_works_2_years,
        "proxy_candidates_eligible_text_5_works_2_years": proxy_candidates_5_works_2_years,
        "proxy_candidates_eligible_text_5_works_3_years": proxy_candidates_5_works_3_years,
        "meets_text_record_threshold": text_eligible_record_count
        >= MIN_TEXT_ELIGIBLE_RECORDS_FOR_MODELLING,
        "meets_proxy_threshold_3_works_2_years": proxy_candidates_3_works_2_years
        >= MIN_PROXY_CANDIDATES_3_WORKS_2_YEARS,
        "meets_proxy_threshold_5_works_3_years": proxy_candidates_5_works_3_years
        >= MIN_PROXY_CANDIDATES_5_WORKS_3_YEARS,
    }
    summary["ready_for_modelling_foundation"] = (
        summary["meets_text_record_threshold"]
        and summary["meets_proxy_threshold_3_works_2_years"]
        and summary["meets_proxy_threshold_5_works_3_years"]
    )

    return author_rows, summary


def write_author_stats_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUTHOR_STAT_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in AUTHOR_STAT_FIELDS})

    return output_path


def write_threshold_summary_csv(summary: dict[str, Any], output_path: Path) -> Path:
    rows = [
        {"threshold": key, "value": value}
        for key, value in summary.items()
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["threshold", "value"])
        writer.writeheader()
        writer.writerows(rows)

    return output_path


def render_author_proxy_report(summary: dict[str, Any], *, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"- Raw work records: {summary['raw_work_records']}",
        f"- Preprocessed records: {summary['preprocessed_records']}",
        f"- Text-eligible records: {summary['text_eligible_records']}",
        f"- Unique authors with stable OpenAlex ids: {summary['unique_authors']}",
        f"- Ready for modelling foundation: {summary['ready_for_modelling_foundation']}",
        "",
        "## Authorship Coverage",
        "",
        f"- Works with authorships: {summary['works_with_authorships']}",
        f"- Authorships total: {summary['authorships_total']}",
        f"- Authorships with author id: {summary['authorships_with_author_id']}",
        f"- Authorships missing author id: {summary['authorships_missing_author_id']}",
        "",
        "## Corpus-Level Thresholds",
        "",
        f"- Authors with >=3 works in corpus: {summary['authors_with_ge_3_works_in_corpus']}",
        f"- Authors with >=5 works in corpus: {summary['authors_with_ge_5_works_in_corpus']}",
        f"- Authors with >=2 distinct years in corpus: {summary['authors_with_ge_2_distinct_years_in_corpus']}",
        f"- Authors with >=3 distinct years in corpus: {summary['authors_with_ge_3_distinct_years_in_corpus']}",
        "",
        "## Eligible-Text Proxy Thresholds",
        "",
        f"- Proxy candidates with >=3 works and >=2 distinct years: {summary['proxy_candidates_eligible_text_3_works_2_years']}",
        f"- Proxy candidates with >=5 works and >=2 distinct years: {summary['proxy_candidates_eligible_text_5_works_2_years']}",
        f"- Proxy candidates with >=5 works and >=3 distinct years: {summary['proxy_candidates_eligible_text_5_works_3_years']}",
    ]

    return "\n".join(lines)

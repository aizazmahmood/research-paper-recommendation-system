"""Preprocessing helpers for normalized OpenAlex corpora."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from recommender_system.corpus_policy import MIN_TEXT_ELIGIBLE_RECORDS_FOR_MODELLING
from recommender_system.openalex_normalize import NORMALIZED_WORK_FIELDS
from recommender_system.text_utils import reconstruct_abstract_text


PREPROCESSED_FIELDS = NORMALIZED_WORK_FIELDS + [
    "combined_text",
    "has_valid_title",
    "has_valid_abstract",
    "has_valid_text",
    "has_valid_authorships",
    "has_valid_references",
    "eligible_for_tfidf",
    "eligible_for_dense",
    "eligible_for_citation_reranker",
]

_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None

    cleaned = _WHITESPACE_RE.sub(" ", value).strip()
    return cleaned or None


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


def load_csv_records(input_path: Path) -> list[dict[str, str]]:
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_raw_work_index(raw_page_paths: list[Path]) -> dict[str, dict[str, Any]]:
    work_index: dict[str, dict[str, Any]] = {}
    for path in raw_page_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        results = payload.get("results", [])
        if not isinstance(results, list):
            continue

        for work in results:
            work_id = work.get("id")
            if isinstance(work_id, str):
                work_index[work_id] = work

    return work_index


def preprocess_record(
    normalized_record: dict[str, Any],
    raw_work: dict[str, Any] | None = None,
) -> dict[str, Any]:
    title = _clean_text(normalized_record.get("title"))
    display_name = _clean_text(normalized_record.get("display_name"))
    title_final = display_name or title

    abstract_text = _clean_text(normalized_record.get("abstract_text"))
    if abstract_text is None and raw_work is not None:
        abstract_text = _clean_text(reconstruct_abstract_text(raw_work.get("abstract_inverted_index")))

    authors_count = _parse_int(normalized_record.get("authors_count"))
    if authors_count is None and raw_work is not None:
        raw_authorships = raw_work.get("authorships")
        if isinstance(raw_authorships, list):
            authors_count = len(raw_authorships)

    referenced_works_count = _parse_int(normalized_record.get("referenced_works_count"))
    if referenced_works_count is None and raw_work is not None:
        raw_references = raw_work.get("referenced_works")
        if isinstance(raw_references, list):
            referenced_works_count = len(raw_references)

    has_valid_title = title_final is not None
    has_valid_abstract = abstract_text is not None
    combined_text = _clean_text(" ".join(part for part in [title_final, abstract_text] if part))
    has_valid_text = has_valid_title and has_valid_abstract and combined_text is not None
    has_valid_authorships = (authors_count or 0) > 0
    has_valid_references = (referenced_works_count or 0) > 0

    record = {
        "work_id": normalized_record.get("work_id"),
        "title": title,
        "display_name": display_name,
        "title_final": title_final,
        "publication_year": _parse_int(normalized_record.get("publication_year")),
        "publication_date": normalized_record.get("publication_date") or None,
        "language": _clean_text(normalized_record.get("language")),
        "cited_by_count": _parse_int(normalized_record.get("cited_by_count")),
        "doi": _clean_text(normalized_record.get("doi")),
        "type": _clean_text(normalized_record.get("type")),
        "has_abstract": _parse_bool(normalized_record.get("has_abstract")) or has_valid_abstract,
        "abstract_text": abstract_text,
        "authors_count": authors_count,
        "referenced_works_count": referenced_works_count,
        "source_name": _clean_text(normalized_record.get("source_name")),
        "primary_topic_id": _clean_text(normalized_record.get("primary_topic_id")),
        "primary_topic_name": _clean_text(normalized_record.get("primary_topic_name")),
        "primary_topic_field_name": _clean_text(normalized_record.get("primary_topic_field_name")),
        "primary_topic_subfield_name": _clean_text(
            normalized_record.get("primary_topic_subfield_name")
        ),
        "compact_topic_summary": _clean_text(normalized_record.get("compact_topic_summary")),
        "compact_authorship_summary": _clean_text(
            normalized_record.get("compact_authorship_summary")
        ),
        "combined_text": combined_text,
        "has_valid_title": has_valid_title,
        "has_valid_abstract": has_valid_abstract,
        "has_valid_text": has_valid_text,
        "has_valid_authorships": has_valid_authorships,
        "has_valid_references": has_valid_references,
        "eligible_for_tfidf": has_valid_text,
        "eligible_for_dense": has_valid_text,
        "eligible_for_citation_reranker": has_valid_text and has_valid_references,
    }
    return record


def preprocess_records(
    normalized_records: list[dict[str, Any]],
    raw_work_index: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    preprocessed_records: list[dict[str, Any]] = []
    for record in normalized_records:
        work_id = record.get("work_id")
        raw_work = raw_work_index.get(work_id) if raw_work_index and isinstance(work_id, str) else None
        preprocessed_records.append(preprocess_record(record, raw_work=raw_work))

    return preprocessed_records


def summarize_preprocessing(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_records = len(records)
    counts = Counter(
        {
            "has_valid_title": sum(1 for record in records if record["has_valid_title"]),
            "has_valid_abstract": sum(1 for record in records if record["has_valid_abstract"]),
            "has_valid_text": sum(1 for record in records if record["has_valid_text"]),
            "has_valid_authorships": sum(1 for record in records if record["has_valid_authorships"]),
            "has_valid_references": sum(1 for record in records if record["has_valid_references"]),
            "eligible_for_tfidf": sum(1 for record in records if record["eligible_for_tfidf"]),
            "eligible_for_dense": sum(1 for record in records if record["eligible_for_dense"]),
            "eligible_for_citation_reranker": sum(
                1 for record in records if record["eligible_for_citation_reranker"]
            ),
        }
    )

    eligibility_rows = [
        {
            "flag": flag,
            "count": count,
            "share": round((count / total_records), 4) if total_records else 0.0,
        }
        for flag, count in counts.items()
    ]

    publication_year_counter = Counter(
        record["publication_year"] for record in records if record.get("publication_year") is not None
    )
    publication_year_rows = [
        {
            "publication_year": year,
            "count": count,
            "share": round((count / total_records), 4) if total_records else 0.0,
        }
        for year, count in sorted(publication_year_counter.items())
    ]

    return {
        "total_records": total_records,
        "eligibility_counts": eligibility_rows,
        "publication_year_distribution": publication_year_rows,
        "text_modelling_ready": counts["eligible_for_tfidf"] >= MIN_TEXT_ELIGIBLE_RECORDS_FOR_MODELLING,
        "text_modelling_threshold": MIN_TEXT_ELIGIBLE_RECORDS_FOR_MODELLING,
    }


def write_preprocessed_csv(records: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREPROCESSED_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field) for field in PREPROCESSED_FIELDS})

    return output_path


def write_summary_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)

    return output_path


def render_preprocessing_report(summary: dict[str, Any], *, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"- Total records: {summary['total_records']}",
        f"- Text-modelling threshold: {summary['text_modelling_threshold']}",
        f"- Meets text-modelling threshold: {summary['text_modelling_ready']}",
        "",
        "## Eligibility Counts",
        "",
    ]

    for row in summary["eligibility_counts"]:
        lines.append(f"- `{row['flag']}`: {row['count']} ({row['share']:.2%})")

    lines.extend(["", "## Publication Year Distribution", ""])
    for row in summary["publication_year_distribution"]:
        lines.append(
            f"- {row['publication_year']}: {row['count']} ({row['share']:.2%})"
        )

    return "\n".join(lines)

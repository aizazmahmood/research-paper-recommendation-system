"""Audit helpers for normalized OpenAlex dissertation corpora."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


MISSINGNESS_FIELDS = ["title", "display_name", "title_final", "abstract_text"]
TYPE_EXAMPLE_LIMIT = 3
TOPIC_EXAMPLE_LIMIT = 3
TOP_GROUP_LIMIT = 15


def load_normalized_records(csv_path: Path) -> list[dict[str, str]]:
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


def _parse_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_missing_text(value: str | None) -> bool:
    return value is None or value.strip() == ""


def _counter_to_rows(counter: Counter[str | int], key_name: str) -> list[dict[str, Any]]:
    rows = []
    total = sum(counter.values())
    for key, count in counter.most_common():
        rows.append(
            {
                key_name: key,
                "count": count,
                "share": round((count / total), 4) if total else 0.0,
            }
        )
    return rows


def _numeric_distribution(values: list[int], key_name: str) -> list[dict[str, Any]]:
    counter = Counter(values)
    rows = []
    total = sum(counter.values())
    for key in sorted(counter):
        rows.append(
            {
                key_name: key,
                "count": counter[key],
                "share": round((counter[key] / total), 4) if total else 0.0,
            }
        )
    return rows


def _numeric_summary(values: list[int]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}

    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": round(mean(values), 2),
        "median": round(median(values), 2),
    }


def _build_group_examples(
    records: list[dict[str, str]],
    *,
    group_field: str,
    limit_groups: int = TOP_GROUP_LIMIT,
    examples_per_group: int = TYPE_EXAMPLE_LIMIT,
) -> list[dict[str, Any]]:
    examples: defaultdict[str, list[str]] = defaultdict(list)
    counts: Counter[str] = Counter()

    for record in records:
        group_value = record.get(group_field) or "UNKNOWN"
        title_value = record.get("title_final") or record.get("display_name") or record.get("title") or ""
        if not title_value:
            continue

        counts[group_value] += 1
        if title_value not in examples[group_value] and len(examples[group_value]) < examples_per_group:
            examples[group_value].append(title_value)

    rows: list[dict[str, Any]] = []
    for group_value, count in counts.most_common(limit_groups):
        rows.append(
            {
                group_field: group_value,
                "count": count,
                "example_titles": " || ".join(examples[group_value]),
            }
        )

    return rows


def audit_corpus(
    normalized_records: list[dict[str, str]],
    raw_records: list[dict[str, Any]],
) -> dict[str, Any]:
    total_records = len(normalized_records)

    year_counter = Counter(
        value for value in (_parse_int(record.get("publication_year")) for record in normalized_records) if value is not None
    )
    type_counter = Counter(record.get("type") or "UNKNOWN" for record in normalized_records)
    source_counter = Counter(record.get("source_name") or "UNKNOWN" for record in normalized_records)
    primary_topic_counter = Counter(
        record.get("primary_topic_name") or "UNKNOWN" for record in normalized_records
    )

    authors_count_values = [
        value for value in (_parse_int(record.get("authors_count")) for record in normalized_records) if value is not None
    ]
    referenced_works_count_values = [
        value
        for value in (
            _parse_int(record.get("referenced_works_count")) for record in normalized_records
        )
        if value is not None
    ]

    missingness_summary = {
        field: {
            "missing_count": sum(1 for record in normalized_records if _is_missing_text(record.get(field))),
            "missing_rate": round(
                sum(1 for record in normalized_records if _is_missing_text(record.get(field))) / total_records,
                4,
            )
            if total_records
            else 0.0,
        }
        for field in MISSINGNESS_FIELDS
    }

    raw_referenced_works_missing_count = sum(
        1 for record in raw_records if not isinstance(record.get("referenced_works"), list)
    )
    raw_referenced_works_missing_rate = (
        round(raw_referenced_works_missing_count / len(raw_records), 4) if raw_records else 0.0
    )

    summary = {
        "total_records": total_records,
        "publication_year_distribution": _counter_to_rows(year_counter, "publication_year"),
        "type_distribution": _counter_to_rows(type_counter, "type"),
        "source_distribution": _counter_to_rows(source_counter, "source_name"),
        "primary_topic_distribution": _counter_to_rows(primary_topic_counter, "primary_topic_name"),
        "missingness": {
            **missingness_summary,
            "referenced_works": {
                "missing_count": raw_referenced_works_missing_count,
                "missing_rate": raw_referenced_works_missing_rate,
            },
        },
        "authors_count_distribution": _numeric_distribution(authors_count_values, "authors_count"),
        "authors_count_summary": _numeric_summary(authors_count_values),
        "referenced_works_count_distribution": _numeric_distribution(
            referenced_works_count_values,
            "referenced_works_count",
        ),
        "referenced_works_count_summary": _numeric_summary(referenced_works_count_values),
        "examples_by_type": _build_group_examples(
            normalized_records,
            group_field="type",
            examples_per_group=TYPE_EXAMPLE_LIMIT,
        ),
        "examples_by_primary_topic": _build_group_examples(
            normalized_records,
            group_field="primary_topic_name",
            examples_per_group=TOPIC_EXAMPLE_LIMIT,
        ),
    }
    return summary


def write_csv_table(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)
    return output_path


def render_markdown_summary(summary: dict[str, Any], *, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"- Total records: {summary['total_records']}",
        "",
        "## Missingness",
        "",
    ]

    for field_name, field_summary in summary["missingness"].items():
        lines.append(
            f"- `{field_name}`: missing={field_summary['missing_count']} "
            f"({field_summary['missing_rate']:.2%})"
        )

    lines.extend(
        [
            "",
            "## Type Distribution",
            "",
        ]
    )
    for row in summary["type_distribution"][:10]:
        lines.append(f"- {row['type']}: {row['count']} ({row['share']:.2%})")

    lines.extend(
        [
            "",
            "## Primary Topic Distribution",
            "",
        ]
    )
    for row in summary["primary_topic_distribution"][:10]:
        lines.append(
            f"- {row['primary_topic_name']}: {row['count']} ({row['share']:.2%})"
        )

    lines.extend(
        [
            "",
            "## Author Count Summary",
            "",
            f"- {summary['authors_count_summary']}",
            "",
            "## Referenced Works Count Summary",
            "",
            f"- {summary['referenced_works_count_summary']}",
        ]
    )

    return "\n".join(lines)


def write_json_summary(summary: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return output_path

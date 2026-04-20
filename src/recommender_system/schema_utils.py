"""Schema summarisation helpers for raw OpenAlex work payloads."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


KEY_FIELDS = [
    "id",
    "title",
    "display_name",
    "publication_year",
    "publication_date",
    "language",
    "cited_by_count",
    "doi",
    "type",
    "authorships",
    "referenced_works",
    "primary_location",
    "primary_topic",
    "topics",
    "abstract_inverted_index",
]

NESTED_FIELDS = [
    "authorships",
    "referenced_works",
    "primary_location",
    "primary_topic",
    "topics",
    "abstract_inverted_index",
]


def load_openalex_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_results(payload: dict[str, Any]) -> list[dict[str, Any]]:
    results = payload.get("results", [])
    return results if isinstance(results, list) else []


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def _describe_lengths(lengths: list[int]) -> dict[str, float | int | None]:
    if not lengths:
        return {"count": 0, "min": None, "max": None, "avg": None}

    return {
        "count": len(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "avg": round(sum(lengths) / len(lengths), 2),
    }


def summarize_top_level_fields(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(record.keys())

    total_records = len(records)
    observed_fields = set(counts)
    observed_fields.update(KEY_FIELDS)

    return {
        field: {
            "present_count": counts.get(field, 0),
            "missing_count": total_records - counts.get(field, 0),
            "presence_rate": round((counts.get(field, 0) / total_records), 4) if total_records else 0.0,
        }
        for field in sorted(observed_fields)
    }


def summarize_missingness(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    total_records = len(records)
    summary: dict[str, dict[str, Any]] = {}

    for field in KEY_FIELDS:
        missing_count = sum(1 for record in records if is_missing(record.get(field)))
        summary[field] = {
            "missing_count": missing_count,
            "present_count": total_records - missing_count,
            "missing_rate": round((missing_count / total_records), 4) if total_records else 0.0,
        }

    return summary


def _summarize_list_field(records: list[dict[str, Any]], field_name: str) -> dict[str, Any]:
    values = [record.get(field_name) for record in records]
    present_values = [value for value in values if isinstance(value, list) and value]
    lengths = [len(value) for value in present_values]
    item_types = sorted({type(item).__name__ for value in present_values for item in value})
    item_keys: set[str] = set()
    nested_keys: dict[str, set[str]] = {}

    for value in present_values:
        for item in value:
            if not isinstance(item, dict):
                continue

            item_keys.update(item.keys())
            for key, nested_value in item.items():
                if isinstance(nested_value, dict):
                    nested_keys.setdefault(key, set()).update(nested_value.keys())

    return {
        "container_type": "list",
        "present_count": len(present_values),
        "missing_count": len(records) - len(present_values),
        "length_stats": _describe_lengths(lengths),
        "item_types": item_types,
        "item_keys": sorted(item_keys),
        "nested_object_keys": {
            key: sorted(subkeys) for key, subkeys in sorted(nested_keys.items())
        },
    }


def _summarize_object_field(records: list[dict[str, Any]], field_name: str) -> dict[str, Any]:
    values = [record.get(field_name) for record in records]
    present_values = [value for value in values if isinstance(value, dict) and value]
    object_keys: set[str] = set()
    nested_keys: dict[str, set[str]] = {}

    for value in present_values:
        object_keys.update(value.keys())
        for key, nested_value in value.items():
            if isinstance(nested_value, dict):
                nested_keys.setdefault(key, set()).update(nested_value.keys())

    return {
        "container_type": "object",
        "present_count": len(present_values),
        "missing_count": len(records) - len(present_values),
        "object_keys": sorted(object_keys),
        "nested_object_keys": {
            key: sorted(subkeys) for key, subkeys in sorted(nested_keys.items())
        },
    }


def _summarize_abstract_inverted_index(records: list[dict[str, Any]]) -> dict[str, Any]:
    values = [record.get("abstract_inverted_index") for record in records]
    present_values = [value for value in values if isinstance(value, dict) and value]
    vocab_sizes = [len(value) for value in present_values]
    token_position_counts = [
        sum(len(positions) for positions in value.values() if isinstance(positions, list))
        for value in present_values
    ]

    return {
        "container_type": "object",
        "present_count": len(present_values),
        "missing_count": len(records) - len(present_values),
        "vocab_size_stats": _describe_lengths(vocab_sizes),
        "token_position_count_stats": _describe_lengths(token_position_counts),
    }


def summarize_nested_structures(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for field_name in NESTED_FIELDS:
        if field_name == "abstract_inverted_index":
            summary[field_name] = _summarize_abstract_inverted_index(records)
        elif field_name in {"authorships", "referenced_works", "topics"}:
            summary[field_name] = _summarize_list_field(records, field_name)
        else:
            summary[field_name] = _summarize_object_field(records, field_name)

    return summary


def summarize_work_payloads(input_paths: list[Path]) -> dict[str, Any]:
    file_summaries: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []

    for path in input_paths:
        payload = load_openalex_payload(path)
        records = extract_results(payload)
        all_records.extend(records)
        file_summaries.append(
            {
                "path": str(path),
                "records_returned": len(records),
                "meta_count": payload.get("meta", {}).get("count"),
                "top_level_fields": sorted({key for record in records for key in record.keys()}),
            }
        )

    summary = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "input_files": file_summaries,
        "total_records": len(all_records),
        "top_level_fields": summarize_top_level_fields(all_records),
        "missingness": summarize_missingness(all_records),
        "nested_structures": summarize_nested_structures(all_records),
    }
    return summary


def render_schema_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# OpenAlex Work Schema Freeze",
        "",
        f"Generated at: {summary['generated_at_utc']}",
        "",
        "## Input Files",
        "",
    ]

    for file_summary in summary["input_files"]:
        lines.append(
            f"- `{file_summary['path']}`: returned={file_summary['records_returned']}, "
            f"meta.count={file_summary['meta_count']}"
        )

    lines.extend(
        [
            "",
            f"## Combined Record Count",
            "",
            f"- Total records inspected: {summary['total_records']}",
            "",
            "## Top-Level Fields",
            "",
            "| Field | Present | Missing | Presence rate |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for field_name, field_summary in summary["top_level_fields"].items():
        lines.append(
            f"| {field_name} | {field_summary['present_count']} | "
            f"{field_summary['missing_count']} | {field_summary['presence_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Missingness for Key Fields",
            "",
            "| Field | Present | Missing | Missing rate |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for field_name, field_summary in summary["missingness"].items():
        lines.append(
            f"| {field_name} | {field_summary['present_count']} | "
            f"{field_summary['missing_count']} | {field_summary['missing_rate']:.2%} |"
        )

    lines.extend(["", "## Nested Structure Summary", ""])
    for field_name, field_summary in summary["nested_structures"].items():
        lines.append(f"### `{field_name}`")
        lines.append("")
        lines.append(f"- Container type: {field_summary['container_type']}")
        lines.append(f"- Present records: {field_summary['present_count']}")
        lines.append(f"- Missing records: {field_summary['missing_count']}")

        if "length_stats" in field_summary:
            length_stats = field_summary["length_stats"]
            lines.append(
                f"- Length stats: min={length_stats['min']}, max={length_stats['max']}, "
                f"avg={length_stats['avg']}"
            )
        if "item_types" in field_summary and field_summary["item_types"]:
            lines.append(f"- Item types: {', '.join(field_summary['item_types'])}")
        if "item_keys" in field_summary and field_summary["item_keys"]:
            lines.append(f"- Item keys: {', '.join(field_summary['item_keys'])}")
        if "object_keys" in field_summary and field_summary["object_keys"]:
            lines.append(f"- Object keys: {', '.join(field_summary['object_keys'])}")
        if "nested_object_keys" in field_summary and field_summary["nested_object_keys"]:
            lines.append("- Nested object keys:")
            for key, nested_keys in field_summary["nested_object_keys"].items():
                lines.append(f"  - {key}: {', '.join(nested_keys)}")
        if "vocab_size_stats" in field_summary:
            vocab_stats = field_summary["vocab_size_stats"]
            token_stats = field_summary["token_position_count_stats"]
            lines.append(
                f"- Vocabulary size stats: min={vocab_stats['min']}, max={vocab_stats['max']}, "
                f"avg={vocab_stats['avg']}"
            )
            lines.append(
                f"- Token position stats: min={token_stats['min']}, max={token_stats['max']}, "
                f"avg={token_stats['avg']}"
            )
        lines.append("")

    return "\n".join(lines)


def write_schema_outputs(summary: dict[str, Any], json_output_path: Path, markdown_output_path: Path) -> None:
    json_output_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_output_path.parent.mkdir(parents=True, exist_ok=True)

    json_output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    markdown_output_path.write_text(render_schema_markdown(summary), encoding="utf-8")

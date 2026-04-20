"""Stable normalization helpers for OpenAlex work records."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from recommender_system.text_utils import reconstruct_abstract_text


NORMALIZED_WORK_FIELDS = [
    "work_id",
    "title",
    "display_name",
    "title_final",
    "publication_year",
    "publication_date",
    "language",
    "cited_by_count",
    "doi",
    "type",
    "has_abstract",
    "abstract_text",
    "authors_count",
    "referenced_works_count",
    "source_name",
    "primary_topic_id",
    "primary_topic_name",
    "primary_topic_field_name",
    "primary_topic_subfield_name",
    "compact_topic_summary",
    "compact_authorship_summary",
]


def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None

    cleaned = value.strip()
    return cleaned or None


def _join_unique_items(values: Iterable[str | None], *, limit: int = 5) -> str | None:
    unique_values: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value or value in seen:
            continue

        seen.add(value)
        unique_values.append(value)
        if len(unique_values) >= limit:
            break

    if not unique_values:
        return None

    return " | ".join(unique_values)


def normalize_work(work: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one OpenAlex work into a stable research preview record."""

    authorships = work.get("authorships") or []
    topics = work.get("topics") or []
    primary_location = work.get("primary_location") or {}
    source = primary_location.get("source") or {}
    primary_topic = work.get("primary_topic") or {}

    display_name = _clean_text(work.get("display_name"))
    title = _clean_text(work.get("title"))
    title_final = display_name or title
    abstract_text = reconstruct_abstract_text(work.get("abstract_inverted_index"))

    compact_topic_summary = _join_unique_items(
        topic.get("display_name") for topic in topics if isinstance(topic, Mapping)
    )
    if compact_topic_summary is None:
        compact_topic_summary = _clean_text(primary_topic.get("display_name"))

    compact_authorship_summary = _join_unique_items(
        authorship.get("author", {}).get("display_name")
        for authorship in authorships
        if isinstance(authorship, Mapping)
    )

    referenced_works = work.get("referenced_works") or []
    referenced_works_count = work.get("referenced_works_count")
    if not isinstance(referenced_works_count, int):
        referenced_works_count = len(referenced_works)

    return {
        "work_id": work.get("id"),
        "title": title,
        "display_name": display_name,
        "title_final": title_final,
        "publication_year": work.get("publication_year"),
        "publication_date": work.get("publication_date"),
        "language": work.get("language"),
        "cited_by_count": work.get("cited_by_count"),
        "doi": work.get("doi"),
        "type": work.get("type"),
        "has_abstract": abstract_text is not None,
        "abstract_text": abstract_text,
        "authors_count": len(authorships),
        "referenced_works_count": referenced_works_count,
        "source_name": _clean_text(source.get("display_name"))
        or _clean_text(primary_location.get("raw_source_name")),
        "primary_topic_id": primary_topic.get("id"),
        "primary_topic_name": _clean_text(primary_topic.get("display_name")),
        "primary_topic_field_name": _clean_text(primary_topic.get("field", {}).get("display_name")),
        "primary_topic_subfield_name": _clean_text(
            primary_topic.get("subfield", {}).get("display_name")
        ),
        "compact_topic_summary": compact_topic_summary,
        "compact_authorship_summary": compact_authorship_summary,
    }


def normalize_works(works: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize an iterable of OpenAlex work records."""

    return [normalize_work(work) for work in works]


def write_normalized_csv(records: list[dict[str, Any]], output_path: Path) -> Path:
    """Write normalized preview records to CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=NORMALIZED_WORK_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field) for field in NORMALIZED_WORK_FIELDS})

    return output_path

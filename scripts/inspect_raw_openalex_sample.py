#!/usr/bin/env python3
"""Inspect a saved raw OpenAlex sample to support schema freezing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.openalex_normalize import normalize_work


DEFAULT_RAW_FILENAME = "openalex_works_computer_science_sample.json"
IMPORTANT_FIELDS = [
    "id",
    "title",
    "display_name",
    "publication_year",
    "publication_date",
    "language",
    "cited_by_count",
    "referenced_works",
    "authorships",
    "primary_location",
    "primary_topic",
    "topics",
    "abstract_inverted_index",
    "doi",
    "type",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a saved OpenAlex raw sample JSON file.")
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Optional path to a raw OpenAlex JSON response.",
    )
    return parser.parse_args()


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def abbreviate_record(record: dict[str, Any]) -> dict[str, Any]:
    normalized = normalize_work(record)
    authorships = record.get("authorships") or []
    topics = record.get("topics") or []
    primary_topic = record.get("primary_topic") or {}

    return {
        "id": record.get("id"),
        "title": record.get("title"),
        "display_name": record.get("display_name"),
        "title_final": normalized.get("title_final"),
        "publication_year": record.get("publication_year"),
        "publication_date": record.get("publication_date"),
        "language": record.get("language"),
        "cited_by_count": record.get("cited_by_count"),
        "doi": record.get("doi"),
        "type": record.get("type"),
        "referenced_works_count": len(record.get("referenced_works") or []),
        "authorships_preview": [
            author.get("author", {}).get("display_name") for author in authorships[:3]
        ],
        "primary_topic_name": primary_topic.get("display_name"),
        "topics_preview": [topic.get("display_name") for topic in topics[:5]],
        "has_abstract": normalized.get("has_abstract"),
        "abstract_preview": (normalized.get("abstract_text") or "")[:200],
    }


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("inspect_raw_openalex_sample")
    settings = get_settings()
    input_path = args.input_path or (settings.raw_data_dir / DEFAULT_RAW_FILENAME)

    if not input_path.exists():
        logger.error("Raw sample file not found: %s", input_path)
        return 1

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    records = payload.get("results", [])

    all_fields = sorted({field for record in records for field in record.keys()})

    print(f"Input file: {input_path}")
    print(f"Dataset size: {len(records)}")
    print("Available top-level fields:")
    for field in all_fields:
        print(f"- {field}")

    print("Missingness summary:")
    for field in IMPORTANT_FIELDS:
        missing_count = sum(1 for record in records if is_missing(record.get(field)))
        missing_fraction = (missing_count / len(records)) if records else 0.0
        print(f"- {field}: {missing_count}/{len(records)} missing ({missing_fraction:.1%})")

    example_count = min(3, len(records))
    print(f"Example records: {example_count}")
    for index, record in enumerate(records[:example_count], start=1):
        print(f"Record {index}:")
        print(json.dumps(abbreviate_record(record), indent=2, ensure_ascii=True))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

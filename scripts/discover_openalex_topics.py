#!/usr/bin/env python3
"""Discover OpenAlex topics relevant to the dissertation seed corpus."""

from __future__ import annotations

import argparse
import csv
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
from recommender_system.openalex_client import OpenAlexClient, OpenAlexClientError


DEFAULT_TOPIC_QUERIES = [
    "computer science",
    "artificial intelligence",
    "machine learning",
    "natural language processing",
    "computer vision",
    "data mining",
]
DEFAULT_RAW_FILENAME = "openalex_topic_discovery.json"
DEFAULT_TABLE_FILENAME = "openalex_topic_discovery.csv"
TOPIC_TABLE_FIELDS = [
    "query",
    "topic_id",
    "topic_display_name",
    "works_count",
    "domain_id",
    "domain_name",
    "field_id",
    "field_name",
    "subfield_id",
    "subfield_name",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Discover OpenAlex topics and hierarchy ids relevant to the dissertation corpus."
    )
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        default=[],
        help="Topic discovery search query. May be provided multiple times.",
    )
    parser.add_argument("--per-page", type=int, default=10, help="Topics returned per query.")
    parser.add_argument("--raw-filename", default=DEFAULT_RAW_FILENAME)
    parser.add_argument("--table-filename", default=DEFAULT_TABLE_FILENAME)
    return parser.parse_args()


def flatten_topic_result(query: str, topic: dict[str, Any]) -> dict[str, Any]:
    domain = topic.get("domain") or {}
    field = topic.get("field") or {}
    subfield = topic.get("subfield") or {}
    return {
        "query": query,
        "topic_id": topic.get("id"),
        "topic_display_name": topic.get("display_name"),
        "works_count": topic.get("works_count"),
        "domain_id": domain.get("id"),
        "domain_name": domain.get("display_name"),
        "field_id": field.get("id"),
        "field_name": field.get("display_name"),
        "subfield_id": subfield.get("id"),
        "subfield_name": subfield.get("display_name"),
    }


def write_topic_table(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TOPIC_TABLE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in TOPIC_TABLE_FIELDS})

    return output_path


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("discover_openalex_topics")
    settings = get_settings()
    settings.require_openalex_api_key()
    client = OpenAlexClient(settings)

    queries = args.queries or DEFAULT_TOPIC_QUERIES
    raw_output_path = settings.raw_data_dir / args.raw_filename
    table_output_path = settings.repo_root / "results" / "tables" / args.table_filename

    raw_payload: dict[str, Any] = {"queries": []}
    flattened_rows: list[dict[str, Any]] = []

    try:
        for query in queries:
            response = client.list_topics(
                search=query,
                per_page=args.per_page,
                select=["id", "display_name", "field", "subfield", "domain", "works_count"],
            )
            raw_payload["queries"].append(
                {
                    "query": query,
                    "response": response,
                }
            )
            flattened_rows.extend(flatten_topic_result(query, topic) for topic in response.get("results", []))
    except OpenAlexClientError as exc:
        logger.error("Topic discovery failed: %s", exc)
        return 1

    raw_output_path.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")
    saved_table_path = write_topic_table(flattened_rows, table_output_path)

    print("OpenAlex topic discovery succeeded.")
    print(f"Queries run: {', '.join(queries)}")
    print(f"Topic rows saved: {len(flattened_rows)}")
    print(f"Raw discovery JSON saved to: {raw_output_path}")
    print(f"Flat discovery table saved to: {saved_table_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

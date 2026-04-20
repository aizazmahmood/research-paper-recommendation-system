#!/usr/bin/env python3
"""Build a larger experimental OpenAlex corpus snapshot using locked policy v1."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.corpus_policy import (
    DEFAULT_CORPUS_SORT,
    DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX,
    DEFAULT_EXPERIMENTAL_CORPUS_PAGES,
    DEFAULT_EXPERIMENTAL_CORPUS_PER_PAGE,
    LOCKED_CORPUS_SELECT_FIELDS_V1,
    get_locked_corpus_filter_v1,
)
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.openalex_client import OpenAlexClient, OpenAlexClientError, build_filter_string
from recommender_system.openalex_normalize import normalize_works, write_normalized_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a larger experimental corpus snapshot using locked dissertation corpus policy v1."
    )
    parser.add_argument("--per-page", type=int, default=DEFAULT_EXPERIMENTAL_CORPUS_PER_PAGE)
    parser.add_argument("--pages", type=int, default=DEFAULT_EXPERIMENTAL_CORPUS_PAGES)
    parser.add_argument("--output-prefix", default=DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX)
    parser.add_argument("--sort", default=DEFAULT_CORPUS_SORT)
    return parser.parse_args()


def _deduplicate_works(works: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    unique_works: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    duplicates = 0
    for work in works:
        work_id = work.get("id")
        if isinstance(work_id, str) and work_id in seen_ids:
            duplicates += 1
            continue

        if isinstance(work_id, str):
            seen_ids.add(work_id)
        unique_works.append(work)

    return unique_works, duplicates


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("build_openalex_experimental_corpus")
    settings = get_settings()
    settings.require_openalex_api_key()
    client = OpenAlexClient(settings)

    filters = get_locked_corpus_filter_v1()
    filter_string = build_filter_string(filters)
    collected_works: list[dict[str, Any]] = []
    raw_page_paths: list[Path] = []
    raw_page_record_counts: list[dict[str, int]] = []

    try:
        for page_number in range(1, args.pages + 1):
            raw_output_path = settings.raw_data_dir / f"{args.output_prefix}_page_{page_number:03d}.json"
            response = client.list_works(
                filters=filters,
                per_page=args.per_page,
                page=page_number,
                sort=args.sort,
                select=LOCKED_CORPUS_SELECT_FIELDS_V1,
                raw_output_path=raw_output_path,
            )
            results = response.get("results", [])
            raw_page_paths.append(raw_output_path)
            raw_page_record_counts.append({"page": page_number, "records": len(results)})
            collected_works.extend(results)
            if not results:
                break
    except OpenAlexClientError as exc:
        logger.error("Experimental corpus build failed: %s", exc)
        return 1

    unique_works, duplicate_count = _deduplicate_works(collected_works)
    normalized_output_path = (
        settings.interim_data_dir / f"{args.output_prefix}_normalized.csv"
    )
    write_normalized_csv(normalize_works(unique_works), normalized_output_path)

    metadata_output_path = settings.interim_data_dir / f"{args.output_prefix}_metadata.json"
    metadata = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "output_prefix": args.output_prefix,
        "filter": filters,
        "filter_string": filter_string,
        "select_fields": LOCKED_CORPUS_SELECT_FIELDS_V1,
        "sort": args.sort,
        "per_page": args.per_page,
        "pages_requested": args.pages,
        "pages_fetched": len(raw_page_paths),
        "raw_page_paths": [str(path) for path in raw_page_paths],
        "raw_page_record_counts": raw_page_record_counts,
        "raw_records_total": len(collected_works),
        "unique_records_total": len(unique_works),
        "duplicate_records_dropped": duplicate_count,
        "normalized_csv_path": str(normalized_output_path),
    }
    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("OpenAlex experimental corpus build succeeded.")
    print(f"Filter used: {filter_string}")
    print(f"Pages fetched: {len(raw_page_paths)}")
    print(f"Per-page size: {args.per_page}")
    print(f"Raw records fetched: {len(collected_works)}")
    print(f"Unique records kept: {len(unique_works)}")
    print(f"Normalized CSV saved to: {normalized_output_path}")
    print(f"Run metadata saved to: {metadata_output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

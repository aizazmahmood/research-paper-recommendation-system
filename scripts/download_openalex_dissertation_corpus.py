#!/usr/bin/env python3
"""Download a larger v1 dissertation corpus snapshot from OpenAlex."""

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
    DEFAULT_CORPUS_OUTPUT_PREFIX,
    DEFAULT_CORPUS_PAGES,
    DEFAULT_CORPUS_PER_PAGE,
    DEFAULT_CORPUS_SORT,
    LOCKED_CORPUS_SELECT_FIELDS_V1,
    get_locked_corpus_filter_v1,
)
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.openalex_client import OpenAlexClient, OpenAlexClientError, build_filter_string
from recommender_system.openalex_normalize import normalize_works, write_normalized_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a modest, reproducible dissertation corpus snapshot using the locked v1 filter."
    )
    parser.add_argument("--per-page", type=int, default=DEFAULT_CORPUS_PER_PAGE)
    parser.add_argument("--pages", type=int, default=DEFAULT_CORPUS_PAGES)
    parser.add_argument("--output-prefix", default=DEFAULT_CORPUS_OUTPUT_PREFIX)
    parser.add_argument("--sort", default=DEFAULT_CORPUS_SORT)
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional sample size. When set, sampling is used instead of paging.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=20260321,
        help="Sample seed used only when --sample-size is set.",
    )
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
    logger = get_logger("download_openalex_dissertation_corpus")
    settings = get_settings()
    settings.require_openalex_api_key()
    client = OpenAlexClient(settings)

    filters = get_locked_corpus_filter_v1()
    filter_string = build_filter_string(filters)

    raw_page_paths: list[Path] = []
    raw_page_record_counts: list[dict[str, int]] = []
    collected_works: list[dict[str, Any]] = []

    try:
        if args.sample_size is not None:
            raw_output_path = settings.raw_data_dir / f"{args.output_prefix}_sample.json"
            response = client.list_works(
                filters=filters,
                per_page=args.sample_size,
                sample=args.sample_size,
                seed=args.sample_seed,
                sort=args.sort,
                select=LOCKED_CORPUS_SELECT_FIELDS_V1,
                raw_output_path=raw_output_path,
            )
            results = response.get("results", [])
            raw_page_paths.append(raw_output_path)
            raw_page_record_counts.append({"page": 1, "records": len(results)})
            collected_works.extend(results)
        else:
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
    except OpenAlexClientError as exc:
        logger.error("Dissertation corpus download failed: %s", exc)
        return 1

    unique_works, duplicate_count = _deduplicate_works(collected_works)
    preview_output_path = settings.raw_data_dir / f"{args.output_prefix}_preview.csv"
    write_normalized_csv(normalize_works(unique_works), preview_output_path)

    metadata_output_path = settings.raw_data_dir / f"{args.output_prefix}_metadata.json"
    metadata = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "output_prefix": args.output_prefix,
        "filter": filters,
        "filter_string": filter_string,
        "select_fields": LOCKED_CORPUS_SELECT_FIELDS_V1,
        "sort": args.sort,
        "per_page": args.per_page,
        "pages_requested": args.pages if args.sample_size is None else 1,
        "sampling": {
            "enabled": args.sample_size is not None,
            "sample_size": args.sample_size,
            "sample_seed": args.sample_seed if args.sample_size is not None else None,
        },
        "raw_page_paths": [str(path) for path in raw_page_paths],
        "raw_page_record_counts": raw_page_record_counts,
        "raw_records_total": len(collected_works),
        "unique_records_total": len(unique_works),
        "duplicate_records_dropped": duplicate_count,
        "preview_csv_path": str(preview_output_path),
    }
    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("OpenAlex dissertation corpus download succeeded.")
    print(f"Filter used: {filter_string}")
    print(f"Pages fetched: {len(raw_page_paths)}")
    print(f"Raw records fetched: {len(collected_works)}")
    print(f"Unique records kept: {len(unique_works)}")
    print(f"Raw JSON pages saved under prefix: {args.output_prefix}")
    print(f"Preview CSV saved to: {preview_output_path}")
    print(f"Run metadata saved to: {metadata_output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

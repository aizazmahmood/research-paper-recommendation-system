#!/usr/bin/env python3
"""Export a reproducible manual-review sample from a normalized corpus preview."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.corpus_audit import load_normalized_records
from recommender_system.corpus_policy import (
    DEFAULT_CORPUS_OUTPUT_PREFIX,
    DEFAULT_MANUAL_REVIEW_SAMPLE_SIZE,
    DEFAULT_MANUAL_REVIEW_SEED,
)
from recommender_system.logging_utils import configure_logging, get_logger


OUTPUT_FIELDS = [
    "work_id",
    "title_final",
    "publication_year",
    "type",
    "source_name",
    "primary_topic_name",
    "compact_topic_summary",
    "abstract_text_truncated",
    "manual_label",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw a reproducible random sample for manual corpus relevance review."
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Path to corpus downloader metadata JSON.",
    )
    parser.add_argument("--sample-size", type=int, default=DEFAULT_MANUAL_REVIEW_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_MANUAL_REVIEW_SEED)
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("sample_openalex_records_for_manual_review")
    settings = get_settings()

    metadata_path = args.metadata_path or (
        settings.raw_data_dir / f"{DEFAULT_CORPUS_OUTPUT_PREFIX}_metadata.json"
    )
    if not metadata_path.exists():
        logger.error("Corpus metadata file not found: %s", metadata_path)
        return 1

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    preview_csv_path = Path(metadata["preview_csv_path"])
    records = load_normalized_records(preview_csv_path)
    if not records:
        logger.error("No normalized records found in preview CSV: %s", preview_csv_path)
        return 1

    sample_size = min(args.sample_size, len(records))
    rng = random.Random(args.seed)
    sampled_records = rng.sample(records, sample_size)

    default_output_path = (
        settings.repo_root
        / "results"
        / "tables"
        / f"{metadata['output_prefix']}_manual_review_sample.csv"
    )
    output_path = args.output_path or default_output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for record in sampled_records:
            writer.writerow(
                {
                    "work_id": record.get("work_id"),
                    "title_final": record.get("title_final"),
                    "publication_year": record.get("publication_year"),
                    "type": record.get("type"),
                    "source_name": record.get("source_name"),
                    "primary_topic_name": record.get("primary_topic_name"),
                    "compact_topic_summary": record.get("compact_topic_summary"),
                    "abstract_text_truncated": (record.get("abstract_text") or "")[:500],
                    "manual_label": "",
                    "notes": "",
                }
            )

    print("Manual review sample export succeeded.")
    print(f"Metadata used: {metadata_path}")
    print(f"Preview CSV used: {preview_csv_path}")
    print(f"Sample size written: {sample_size}")
    print(f"Random seed used: {args.seed}")
    print(f"Output CSV saved to: {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

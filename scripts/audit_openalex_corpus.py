#!/usr/bin/env python3
"""Audit a downloaded OpenAlex dissertation corpus snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.corpus_audit import (
    audit_corpus,
    load_normalized_records,
    load_raw_work_records,
    render_markdown_summary,
    write_csv_table,
    write_json_summary,
)
from recommender_system.corpus_policy import DEFAULT_CORPUS_OUTPUT_PREFIX
from recommender_system.logging_utils import configure_logging, get_logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a local OpenAlex dissertation corpus snapshot.")
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Path to the downloader metadata JSON.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Optional prefix for audit outputs. Defaults to the corpus metadata prefix.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("audit_openalex_corpus")
    settings = get_settings()

    metadata_path = args.metadata_path or (
        settings.raw_data_dir / f"{DEFAULT_CORPUS_OUTPUT_PREFIX}_metadata.json"
    )
    if not metadata_path.exists():
        logger.error("Corpus metadata file not found: %s", metadata_path)
        return 1

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    output_prefix = args.output_prefix or metadata["output_prefix"]
    preview_csv_path = Path(metadata["preview_csv_path"])
    raw_page_paths = [Path(path) for path in metadata["raw_page_paths"]]

    normalized_records = load_normalized_records(preview_csv_path)
    raw_records = load_raw_work_records(raw_page_paths)
    summary = audit_corpus(normalized_records, raw_records)

    results_dir = settings.repo_root / "results" / "tables"
    markdown_path = results_dir / f"{output_prefix}_audit.md"
    json_path = results_dir / f"{output_prefix}_audit_summary.json"
    markdown_path.write_text(
        render_markdown_summary(summary, title=f"{output_prefix} Audit Summary"),
        encoding="utf-8",
    )
    write_json_summary(summary, json_path)

    csv_outputs = {
        "publication_year_distribution": results_dir / f"{output_prefix}_year_distribution.csv",
        "type_distribution": results_dir / f"{output_prefix}_type_distribution.csv",
        "source_distribution": results_dir / f"{output_prefix}_source_distribution.csv",
        "primary_topic_distribution": results_dir / f"{output_prefix}_primary_topic_distribution.csv",
        "authors_count_distribution": results_dir / f"{output_prefix}_authors_count_distribution.csv",
        "referenced_works_count_distribution": results_dir
        / f"{output_prefix}_referenced_works_count_distribution.csv",
        "examples_by_type": results_dir / f"{output_prefix}_examples_by_type.csv",
        "examples_by_primary_topic": results_dir / f"{output_prefix}_examples_by_primary_topic.csv",
    }

    for summary_key, output_path in csv_outputs.items():
        write_csv_table(summary[summary_key], output_path)

    print("OpenAlex corpus audit succeeded.")
    print(f"Metadata used: {metadata_path}")
    print(f"Total records audited: {summary['total_records']}")
    print(f"Markdown summary saved to: {markdown_path}")
    print(f"JSON summary saved to: {json_path}")
    print(f"CSV tables saved under prefix: {output_prefix}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

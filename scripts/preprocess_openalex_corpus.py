#!/usr/bin/env python3
"""Preprocess a normalized OpenAlex corpus snapshot for later experiments."""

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
from recommender_system.corpus_policy import DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.preprocess import (
    load_csv_records,
    load_raw_work_index,
    preprocess_records,
    render_preprocessing_report,
    summarize_preprocessing,
    write_preprocessed_csv,
    write_summary_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a normalized OpenAlex corpus for downstream text-based experiments."
    )
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("preprocess_openalex_corpus")
    settings = get_settings()

    metadata_path = args.metadata_path or (
        settings.interim_data_dir / f"{DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX}_metadata.json"
    )
    if not metadata_path.exists():
        logger.error("Experimental corpus metadata file not found: %s", metadata_path)
        return 1

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    output_prefix = args.output_prefix or metadata["output_prefix"]
    normalized_csv_path = Path(metadata["normalized_csv_path"])
    raw_page_paths = [Path(path) for path in metadata["raw_page_paths"]]

    normalized_records = load_csv_records(normalized_csv_path)
    raw_work_index = load_raw_work_index(raw_page_paths)
    preprocessed_records = preprocess_records(normalized_records, raw_work_index=raw_work_index)
    summary = summarize_preprocessing(preprocessed_records)

    processed_csv_path = settings.processed_data_dir / f"{output_prefix}_preprocessed.csv"
    write_preprocessed_csv(preprocessed_records, processed_csv_path)

    results_dir = settings.repo_root / "results" / "tables"
    eligibility_counts_path = results_dir / f"{output_prefix}_eligibility_counts.csv"
    publication_years_path = results_dir / f"{output_prefix}_preprocessed_year_distribution.csv"
    report_path = results_dir / f"{output_prefix}_preprocessing_report.md"
    summary_json_path = results_dir / f"{output_prefix}_preprocessing_summary.json"

    write_summary_csv(summary["eligibility_counts"], eligibility_counts_path)
    write_summary_csv(summary["publication_year_distribution"], publication_years_path)
    report_path.write_text(
        render_preprocessing_report(summary, title=f"{output_prefix} Preprocessing Report"),
        encoding="utf-8",
    )
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("OpenAlex corpus preprocessing succeeded.")
    print(f"Metadata used: {metadata_path}")
    print(f"Records processed: {summary['total_records']}")
    print(f"Eligible for TF-IDF: {next(row['count'] for row in summary['eligibility_counts'] if row['flag'] == 'eligible_for_tfidf')}")
    print(f"Eligible for citation reranker: {next(row['count'] for row in summary['eligibility_counts'] if row['flag'] == 'eligible_for_citation_reranker')}")
    print(f"Processed CSV saved to: {processed_csv_path}")
    print(f"Preprocessing report saved to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

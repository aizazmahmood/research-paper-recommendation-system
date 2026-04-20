#!/usr/bin/env python3
"""Build a temporal evaluation dataset from the experimental OpenAlex corpus."""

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
from recommender_system.corpus_policy import (
    DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX,
    DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX,
    DEFAULT_TEMPORAL_MIN_DISTINCT_YEARS,
    DEFAULT_TEMPORAL_MIN_TRAIN_PAPERS,
    DEFAULT_TEMPORAL_MIN_VALID_TEST_REFERENCES,
    DEFAULT_TEMPORAL_MIN_WORKS_PER_AUTHOR,
)
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.temporal_split import (
    COUNT_ROW_FIELDS,
    PROXY_USER_SUMMARY_FIELDS,
    TEMPORAL_INSTANCE_FIELDS,
    TemporalThresholds,
    build_temporal_evaluation_dataset,
    load_preprocessed_records,
    load_raw_work_records,
    render_temporal_report,
    write_csv_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the temporal evaluation dataset using author-history proxy users."
    )
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--preprocessed-path", type=Path, default=None)
    parser.add_argument("--output-prefix", default=DEFAULT_TEMPORAL_EVAL_OUTPUT_PREFIX)
    parser.add_argument("--minimum-works-per-author", type=int, default=DEFAULT_TEMPORAL_MIN_WORKS_PER_AUTHOR)
    parser.add_argument("--minimum-distinct-years", type=int, default=DEFAULT_TEMPORAL_MIN_DISTINCT_YEARS)
    parser.add_argument(
        "--minimum-valid-test-references",
        type=int,
        default=DEFAULT_TEMPORAL_MIN_VALID_TEST_REFERENCES,
    )
    parser.add_argument("--minimum-training-papers", type=int, default=DEFAULT_TEMPORAL_MIN_TRAIN_PAPERS)
    parser.add_argument(
        "--allow-seen-items",
        action="store_true",
        help="If set, keep training-history items in relevance filtering and candidate counting.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("build_temporal_evaluation_dataset")
    settings = get_settings()

    metadata_path = args.metadata_path or (
        settings.interim_data_dir / f"{DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX}_metadata.json"
    )
    if not metadata_path.exists():
        logger.error("Experimental corpus metadata file not found: %s", metadata_path)
        return 1

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    preprocessed_path = args.preprocessed_path or (
        settings.processed_data_dir / f"{DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX}_preprocessed.csv"
    )
    if not preprocessed_path.exists():
        logger.error("Preprocessed corpus file not found: %s", preprocessed_path)
        return 1

    raw_page_paths = [Path(path) for path in metadata["raw_page_paths"]]
    preprocessed_records = load_preprocessed_records(preprocessed_path)
    raw_work_records = load_raw_work_records(raw_page_paths)

    thresholds = TemporalThresholds(
        minimum_works_per_author=args.minimum_works_per_author,
        minimum_distinct_years=args.minimum_distinct_years,
        minimum_valid_test_references=args.minimum_valid_test_references,
        minimum_training_papers=args.minimum_training_papers,
        unseen_only=not args.allow_seen_items,
    )
    proxy_user_rows, temporal_instances, count_rows, summary = build_temporal_evaluation_dataset(
        raw_work_records,
        preprocessed_records,
        thresholds=thresholds,
    )

    results_dir = settings.repo_root / "results" / "tables"
    proxy_user_summary_path = results_dir / f"{args.output_prefix}_proxy_user_summary.csv"
    temporal_instances_path = results_dir / f"{args.output_prefix}_instances.csv"
    threshold_counts_path = results_dir / f"{args.output_prefix}_threshold_exclusion_counts.csv"
    summary_json_path = results_dir / f"{args.output_prefix}_summary.json"
    report_path = results_dir / f"{args.output_prefix}_report.md"

    write_csv_rows(proxy_user_rows, PROXY_USER_SUMMARY_FIELDS, proxy_user_summary_path)
    write_csv_rows(temporal_instances, TEMPORAL_INSTANCE_FIELDS, temporal_instances_path)
    write_csv_rows(count_rows, COUNT_ROW_FIELDS, threshold_counts_path)
    summary["source_paths"] = {
        "metadata_path": str(metadata_path),
        "preprocessed_path": str(preprocessed_path),
    }
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(
        render_temporal_report(summary, title=f"{args.output_prefix} Temporal Evaluation Report"),
        encoding="utf-8",
    )

    print("Temporal evaluation dataset build succeeded.")
    print(f"Metadata used: {metadata_path}")
    print(f"Preprocessed corpus used: {preprocessed_path}")
    print(f"Total proxy authors considered: {summary['total_proxy_authors_considered']}")
    print(f"Total valid split instances: {summary['total_valid_split_instances']}")
    print(f"Surviving instances leakage-free: {summary['surviving_instances_have_no_temporal_leakage']}")
    print(f"Train profile size mean/median: {summary['train_profile_size_stats']['mean']} / {summary['train_profile_size_stats']['median']}")
    print(f"Valid relevance count mean/median: {summary['valid_relevance_count_stats']['mean']} / {summary['valid_relevance_count_stats']['median']}")
    print(f"Summary JSON saved to: {summary_json_path}")
    print(f"Instances CSV saved to: {temporal_instances_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

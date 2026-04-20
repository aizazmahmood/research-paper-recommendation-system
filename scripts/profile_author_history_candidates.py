#!/usr/bin/env python3
"""Profile candidate author-history proxy users from the experimental corpus."""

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
from recommender_system.user_proxy import (
    build_author_statistics,
    load_preprocessed_records,
    load_raw_work_records,
    render_author_proxy_report,
    write_author_stats_csv,
    write_threshold_summary_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile candidate author-history proxy users from the preprocessed experimental corpus."
    )
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--preprocessed-path", type=Path, default=None)
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("profile_author_history_candidates")
    settings = get_settings()

    metadata_path = args.metadata_path or (
        settings.interim_data_dir / f"{DEFAULT_EXPERIMENTAL_CORPUS_OUTPUT_PREFIX}_metadata.json"
    )
    if not metadata_path.exists():
        logger.error("Experimental corpus metadata file not found: %s", metadata_path)
        return 1

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    output_prefix = args.output_prefix or metadata["output_prefix"]
    preprocessed_path = args.preprocessed_path or (
        settings.processed_data_dir / f"{output_prefix}_preprocessed.csv"
    )
    if not preprocessed_path.exists():
        logger.error("Preprocessed corpus file not found: %s", preprocessed_path)
        return 1

    raw_page_paths = [Path(path) for path in metadata["raw_page_paths"]]
    raw_work_records = load_raw_work_records(raw_page_paths)
    preprocessed_records = load_preprocessed_records(preprocessed_path)
    author_rows, summary = build_author_statistics(raw_work_records, preprocessed_records)

    results_dir = settings.repo_root / "results" / "tables"
    author_stats_path = results_dir / f"{output_prefix}_author_proxy_candidates.csv"
    threshold_summary_path = results_dir / f"{output_prefix}_author_proxy_thresholds.csv"
    summary_json_path = results_dir / f"{output_prefix}_author_proxy_summary.json"
    report_path = results_dir / f"{output_prefix}_author_proxy_report.md"

    write_author_stats_csv(author_rows, author_stats_path)
    write_threshold_summary_csv(summary, threshold_summary_path)
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(
        render_author_proxy_report(summary, title=f"{output_prefix} Author Proxy Report"),
        encoding="utf-8",
    )

    print("Author-history candidate profiling succeeded.")
    print(f"Metadata used: {metadata_path}")
    print(f"Preprocessed corpus used: {preprocessed_path}")
    print(f"Unique authors profiled: {summary['unique_authors']}")
    print(f"Proxy candidates >=3 works and >=2 years: {summary['proxy_candidates_eligible_text_3_works_2_years']}")
    print(f"Proxy candidates >=5 works and >=3 years: {summary['proxy_candidates_eligible_text_5_works_3_years']}")
    print(f"Author stats CSV saved to: {author_stats_path}")
    print(f"Author proxy report saved to: {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

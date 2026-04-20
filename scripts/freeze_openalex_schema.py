#!/usr/bin/env python3
"""Freeze the observed OpenAlex work schema from raw payload files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.schema_utils import summarize_work_payloads, write_schema_outputs


DEFAULT_JSON_OUTPUT = "openalex_work_schema_summary.json"
DEFAULT_MARKDOWN_OUTPUT = "openalex_work_schema_report.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect raw OpenAlex work files and freeze the observed schema."
    )
    parser.add_argument(
        "--input-path",
        action="append",
        dest="input_paths",
        default=[],
        type=Path,
        help="Raw OpenAlex work JSON file to inspect. May be provided multiple times.",
    )
    parser.add_argument("--json-output", default=DEFAULT_JSON_OUTPUT)
    parser.add_argument("--markdown-output", default=DEFAULT_MARKDOWN_OUTPUT)
    return parser.parse_args()


def discover_default_input_paths(raw_data_dir: Path) -> list[Path]:
    return sorted(
        path for path in raw_data_dir.glob("openalex_*.json") if "topic_discovery" not in path.name
    )


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("freeze_openalex_schema")
    settings = get_settings()

    input_paths = args.input_paths or discover_default_input_paths(settings.raw_data_dir)
    if not input_paths:
        logger.error("No raw OpenAlex work files found to inspect.")
        return 1

    summary = summarize_work_payloads(input_paths)
    json_output_path = settings.repo_root / "results" / "tables" / args.json_output
    markdown_output_path = settings.repo_root / "results" / "tables" / args.markdown_output
    write_schema_outputs(summary, json_output_path, markdown_output_path)

    print("OpenAlex schema freeze succeeded.")
    print(f"Input files inspected: {len(input_paths)}")
    print(f"Combined records inspected: {summary['total_records']}")
    print(f"Schema JSON saved to: {json_output_path}")
    print(f"Schema markdown saved to: {markdown_output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

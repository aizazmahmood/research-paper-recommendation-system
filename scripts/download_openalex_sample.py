#!/usr/bin/env python3
"""Download a small topic-led OpenAlex sample for local inspection."""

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
from recommender_system.openalex_normalize import normalize_works, write_normalized_csv
from recommender_system.openalex_client import OpenAlexClient, OpenAlexClientError


DEFAULT_PRIMARY_TOPIC_FIELD_ID = "https://openalex.org/fields/17"
DEFAULT_PRIMARY_TOPIC_SUBFIELD_ID = "https://openalex.org/subfields/1702"
DEFAULT_RAW_FILENAME = "openalex_works_topic_sample.json"
DEFAULT_PREVIEW_FILENAME = "openalex_works_topic_sample_preview.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a small OpenAlex works sample and save raw plus preview outputs."
    )
    parser.add_argument("--per-page", type=int, default=25, help="Number of works to request.")
    parser.add_argument(
        "--primary-topic-field-id",
        default=DEFAULT_PRIMARY_TOPIC_FIELD_ID,
        help="Primary topic field id used to filter the sample.",
    )
    parser.add_argument(
        "--primary-topic-subfield-id",
        default=DEFAULT_PRIMARY_TOPIC_SUBFIELD_ID,
        help="Primary topic subfield id used to filter the sample.",
    )
    parser.add_argument(
        "--from-year",
        type=int,
        default=2021,
        help="Keep works published from this year onward.",
    )
    parser.add_argument(
        "--raw-filename",
        default=DEFAULT_RAW_FILENAME,
        help="Filename for the exact raw JSON response.",
    )
    parser.add_argument(
        "--preview-filename",
        default=DEFAULT_PREVIEW_FILENAME,
        help="Filename for the flat preview output.",
    )
    parser.add_argument("--language", default="en", help="Language filter for the sample.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("download_openalex_sample")
    settings = get_settings()
    settings.require_openalex_api_key()
    client = OpenAlexClient(settings)

    raw_path = settings.raw_data_dir / args.raw_filename
    preview_path = settings.raw_data_dir / args.preview_filename

    filters = {
        "primary_topic.field.id": args.primary_topic_field_id,
        "primary_topic.subfield.id": args.primary_topic_subfield_id,
        "publication_year": f">{args.from_year - 1}",
        "language": args.language,
        "has_abstract": True,
        "has_references": True,
        "is_paratext": False,
        "is_retracted": False,
    }

    try:
        response = client.list_works(
            filters=filters,
            per_page=args.per_page,
            sort="publication_date:desc",
            raw_output_path=raw_path,
        )
    except OpenAlexClientError as exc:
        logger.error("OpenAlex sample download failed: %s", exc)
        return 1

    results = response.get("results", [])
    saved_preview_path = write_normalized_csv(normalize_works(results), preview_path)

    print("OpenAlex sample download succeeded.")
    print(
        "Filters: "
        f"primary_topic.field.id={args.primary_topic_field_id}, "
        f"primary_topic.subfield.id={args.primary_topic_subfield_id}, "
        f"publication_year>={args.from_year}, language={args.language}, "
        "has_abstract=true, has_references=true, is_paratext=false, is_retracted=false"
    )
    print(f"Records downloaded: {len(results)}")
    print(f"Raw JSON saved to: {raw_path}")
    print(f"Preview file saved to: {saved_preview_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

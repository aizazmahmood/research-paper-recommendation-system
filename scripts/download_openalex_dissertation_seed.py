#!/usr/bin/env python3
"""Download a small, reproducible dissertation seed corpus from OpenAlex."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.corpus_policy import get_locked_corpus_filter_v1
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.openalex_client import OpenAlexClient, OpenAlexClientError, build_filter_string
from recommender_system.openalex_normalize import normalize_works, write_normalized_csv


DEFAULT_RAW_FILENAME = "openalex_dissertation_seed.json"
DEFAULT_PREVIEW_FILENAME = "openalex_dissertation_seed_preview.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a small dissertation seed corpus using topic-based OpenAlex filters."
    )
    parser.add_argument(
        "--topics-id",
        action="append",
        default=[],
        help="OpenAlex topic id to include. May be provided multiple times.",
    )
    parser.add_argument(
        "--topics-field-id",
        action="append",
        default=[],
        help="OpenAlex topic field id to include. May be provided multiple times.",
    )
    parser.add_argument(
        "--topics-subfield-id",
        action="append",
        default=[],
        help="OpenAlex topic subfield id to include. May be provided multiple times.",
    )
    parser.add_argument(
        "--primary-topic-id",
        action="append",
        default=[],
        help="OpenAlex primary topic id to include. May be provided multiple times.",
    )
    parser.add_argument(
        "--primary-topic-field-id",
        action="append",
        default=[],
        help="OpenAlex primary topic field id to include. May be provided multiple times.",
    )
    parser.add_argument(
        "--primary-topic-subfield-id",
        action="append",
        default=[],
        help="OpenAlex primary topic subfield id to include. May be provided multiple times.",
    )
    parser.add_argument("--from-year", type=int, default=2021)
    parser.add_argument("--language", default="en")
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--sample-seed", type=int, default=20260320)
    parser.add_argument("--type", action="append", dest="types", default=[])
    parser.add_argument("--raw-filename", default=DEFAULT_RAW_FILENAME)
    parser.add_argument("--preview-filename", default=DEFAULT_PREVIEW_FILENAME)
    return parser.parse_args()


def build_seed_filters(args: argparse.Namespace) -> dict[str, object]:
    locked_filter = get_locked_corpus_filter_v1()
    default_primary_topic_field_ids = list(args.primary_topic_field_id)
    default_primary_topic_subfield_ids = list(args.primary_topic_subfield_id)
    if not any(
        [
            args.topics_id,
            args.topics_field_id,
            args.topics_subfield_id,
            args.primary_topic_id,
            default_primary_topic_field_ids,
            default_primary_topic_subfield_ids,
        ]
    ):
        default_primary_topic_field_ids = [str(locked_filter["primary_topic.field.id"])]
        default_primary_topic_subfield_ids = [str(locked_filter["primary_topic.subfield.id"])]

    topic_filters = {
        "topics.id": args.topics_id or None,
        "topics.field.id": args.topics_field_id or None,
        "topics.subfield.id": args.topics_subfield_id or None,
        "primary_topic.id": args.primary_topic_id or None,
        "primary_topic.field.id": default_primary_topic_field_ids or None,
        "primary_topic.subfield.id": default_primary_topic_subfield_ids or None,
    }

    if not any(value for value in topic_filters.values()):
        raise RuntimeError(
            "At least one topic-based filter is required. "
            "Use the discovery script first, then pass topic or primary-topic ids explicitly."
        )

    filters: dict[str, object] = {
        **topic_filters,
        "publication_year": f">{args.from_year - 1}",
        "language": args.language,
        "has_abstract": True,
        "has_references": True,
        "is_paratext": False,
        "is_retracted": False,
    }
    if args.types:
        filters["type"] = args.types

    return filters


def main() -> int:
    args = parse_args()
    configure_logging()
    logger = get_logger("download_openalex_dissertation_seed")
    settings = get_settings()
    settings.require_openalex_api_key()
    client = OpenAlexClient(settings)

    raw_output_path = settings.raw_data_dir / args.raw_filename
    preview_output_path = settings.raw_data_dir / args.preview_filename

    try:
        filters = build_seed_filters(args)
        response = client.list_works(
            filters=filters,
            per_page=args.sample_size,
            sample=args.sample_size,
            seed=args.sample_seed,
            raw_output_path=raw_output_path,
        )
    except (OpenAlexClientError, RuntimeError) as exc:
        logger.error("Dissertation seed download failed: %s", exc)
        return 1

    results = response.get("results", [])
    saved_preview_path = write_normalized_csv(normalize_works(results), preview_output_path)
    filter_string = build_filter_string(filters)

    print("OpenAlex dissertation seed download succeeded.")
    print(f"Filter used: {filter_string}")
    print(f"Sample size requested: {args.sample_size}")
    print(f"Sample seed used: {args.sample_seed}")
    print(f"Records downloaded: {len(results)}")
    print(f"Raw JSON saved to: {raw_output_path}")
    print(f"Preview CSV saved to: {saved_preview_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

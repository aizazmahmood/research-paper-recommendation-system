#!/usr/bin/env python3
"""Check environment loading and basic OpenAlex connectivity."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.logging_utils import configure_logging, get_logger
from recommender_system.openalex_client import OpenAlexClient, OpenAlexClientError


COMPUTER_SCIENCE_FIELD_ID = "https://openalex.org/fields/17"


def main() -> int:
    configure_logging()
    logger = get_logger("check_openalex_connection")
    settings = get_settings()
    settings.require_openalex_api_key()
    client = OpenAlexClient(settings)

    try:
        response = client.list_works(
            filters={
                "primary_topic.field.id": COMPUTER_SCIENCE_FIELD_ID,
                "publication_year": 2024,
                "language": "en",
                "has_abstract": True,
                "is_paratext": False,
                "is_retracted": False,
            },
            per_page=1,
            select=[
                "id",
                "display_name",
                "publication_year",
                "cited_by_count",
                "primary_topic",
            ],
        )
    except OpenAlexClientError as exc:
        logger.error("OpenAlex connectivity check failed: %s", exc)
        return 1

    results = response.get("results", [])
    first_result = results[0] if results else {}
    total_matches = response.get("meta", {}).get("count")
    first_primary_topic = (first_result.get("primary_topic") or {}).get("display_name", "n/a")

    print("OpenAlex connectivity check succeeded.")
    print(f"Base URL: {settings.openalex_base_url}")
    print(f"API key configured: {'yes' if settings.has_openalex_api_key else 'no'}")
    print(f"Mailto configured: {'yes' if settings.openalex_mailto else 'no'}")
    print(f"Filter used: primary_topic.field.id={COMPUTER_SCIENCE_FIELD_ID}, publication_year=2024")
    print(f"Results returned: {len(results)}")

    if total_matches is not None:
        print(f"Matched works estimate: {total_matches}")

    if first_result:
        print(
            "First work: "
            f"{first_result.get('id', 'n/a')} | "
            f"{first_result.get('display_name', 'n/a')} | "
            f"year={first_result.get('publication_year', 'n/a')} | "
            f"cited_by_count={first_result.get('cited_by_count', 'n/a')} | "
            f"primary_topic={first_primary_topic}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

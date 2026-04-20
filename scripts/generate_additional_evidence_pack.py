"""Generate additional dissertation evidence artifacts from saved experiment outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from recommender_system.config import get_settings
from recommender_system.evidence_pack import generate_additional_evidence_pack
from recommender_system.logging_utils import configure_logging, get_logger


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate extra dissertation figures and appendix tables from saved results."
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to a local .env file.",
    )
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    settings = get_settings(env_file=args.env_file)

    summary = generate_additional_evidence_pack(settings)
    LOGGER.info("Shared frozen instance count: %s", summary["shared_instance_count"])
    LOGGER.info("Generated %s extra figures.", len(summary["generated_figures"]))
    LOGGER.info("Generated %s extra tables.", len(summary["generated_tables"]))
    if summary["skipped_figures"]:
        LOGGER.info("Skipped figures: %s", summary["skipped_figures"])
    if summary["skipped_tables"]:
        LOGGER.info("Skipped tables: %s", summary["skipped_tables"])
    LOGGER.info("Evidence expansion manifest: %s", summary["manifest_path"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

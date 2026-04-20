from pathlib import Path

import pytest

from recommender_system.config import Settings


def test_settings_resolve_relative_data_directories() -> None:
    settings = Settings(project_data_dir=Path("data"))

    assert settings.data_dir == settings.repo_root / "data"
    assert settings.raw_data_dir == settings.data_dir / "raw"
    assert settings.interim_data_dir == settings.data_dir / "interim"
    assert settings.processed_data_dir == settings.data_dir / "processed"


def test_require_openalex_api_key_raises_when_missing() -> None:
    settings = Settings()

    with pytest.raises(RuntimeError, match="OPENALEX_API_KEY"):
        settings.require_openalex_api_key()

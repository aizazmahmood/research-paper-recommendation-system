"""Environment-backed project configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = REPO_ROOT / ".env"


def _clean_env_value(value: str | None) -> str | None:
    if value is None:
        return None

    cleaned = value.strip()
    return cleaned or None


def _load_env_file(env_file: Path) -> None:
    if not env_file.exists():
        return

    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue

        parsed_value = value.strip()
        if parsed_value and parsed_value[0] == parsed_value[-1] and parsed_value[0] in {'"', "'"}:
            parsed_value = parsed_value[1:-1]

        os.environ[key] = parsed_value


@dataclass(slots=True)
class Settings:
    """Typed project settings loaded from environment variables."""

    openalex_api_key: str | None = None
    openalex_base_url: str = "https://api.openalex.org"
    openalex_mailto: str | None = None
    project_data_dir: Path = Path("data")

    @property
    def repo_root(self) -> Path:
        return REPO_ROOT

    @property
    def data_dir(self) -> Path:
        if self.project_data_dir.is_absolute():
            return self.project_data_dir

        return self.repo_root / self.project_data_dir

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim_data_dir(self) -> Path:
        return self.data_dir / "interim"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def has_openalex_api_key(self) -> bool:
        return self.openalex_api_key is not None

    def ensure_project_directories(self) -> None:
        for directory in (self.data_dir, self.raw_data_dir, self.interim_data_dir, self.processed_data_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def require_openalex_api_key(self) -> str:
        if self.openalex_api_key is None:
            raise RuntimeError(
                "OPENALEX_API_KEY is required for this operation. "
                "Set it in the environment or in a local .env file."
            )

        return self.openalex_api_key

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        _load_env_file(env_file or DEFAULT_ENV_FILE)

        settings = cls(
            openalex_api_key=_clean_env_value(os.getenv("OPENALEX_API_KEY")),
            openalex_base_url=os.getenv("OPENALEX_BASE_URL", "https://api.openalex.org").rstrip("/"),
            openalex_mailto=_clean_env_value(os.getenv("OPENALEX_MAILTO")),
            project_data_dir=Path(os.getenv("PROJECT_DATA_DIR", "data")),
        )
        settings.ensure_project_directories()
        return settings


def get_settings(env_file: Path | None = None) -> Settings:
    """Load project settings and ensure the local data directories exist."""

    return Settings.from_env(env_file=env_file)

"""Minimal reusable client for list-style OpenAlex API access."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import requests

from recommender_system.config import Settings


PrimitiveFilterValue = str | int | float | bool
FilterValue = PrimitiveFilterValue | Sequence[PrimitiveFilterValue]


class OpenAlexClientError(RuntimeError):
    """Base exception for OpenAlex client failures."""


class OpenAlexHTTPError(OpenAlexClientError):
    """Raised when OpenAlex returns a non-success HTTP response."""


def _normalise_filter_value(value: PrimitiveFilterValue) -> str:
    if isinstance(value, bool):
        return str(value).lower()

    return str(value)


def _to_filter_id_value(value: PrimitiveFilterValue) -> PrimitiveFilterValue:
    if not isinstance(value, str):
        return value

    stripped = value.strip()
    openalex_prefix = "https://openalex.org/"
    if stripped.startswith(openalex_prefix):
        return stripped.removeprefix(openalex_prefix).split("/")[-1]

    return stripped


def build_filter_string(filters: Mapping[str, FilterValue] | str | None) -> str | None:
    """Convert a filter mapping into the OpenAlex `filter` query format."""

    if filters is None:
        return None

    if isinstance(filters, str):
        return filters

    parts: list[str] = []
    for key, value in filters.items():
        if value is None:
            continue

        if key.endswith(".id") or key == "id":
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                value = [_to_filter_id_value(item) for item in value]
            else:
                value = _to_filter_id_value(value)

        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            serialised = "|".join(_normalise_filter_value(item) for item in value)
        else:
            serialised = _normalise_filter_value(value)

        parts.append(f"{key}:{serialised}")

    return ",".join(parts) if parts else None


class OpenAlexClient:
    """Small wrapper around the OpenAlex REST API."""

    def __init__(
        self,
        settings: Settings,
        *,
        session: requests.Session | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.settings = settings
        self.base_url = settings.openalex_base_url.rstrip("/")
        self.session = session or requests.Session()
        self.timeout_seconds = timeout_seconds
        self.session.headers.setdefault("User-Agent", "recommender-system-phase1/0.1.0")

    def _build_params(
        self,
        *,
        filters: Mapping[str, FilterValue] | str | None = None,
        per_page: int | None = None,
        page: int | None = None,
        cursor: str | None = None,
        sort: str | None = None,
        search: str | None = None,
        sample: int | None = None,
        seed: int | None = None,
        select: Sequence[str] | str | None = None,
        extra_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {}

        filter_string = build_filter_string(filters)
        if filter_string:
            params["filter"] = filter_string

        if per_page is not None:
            params["per-page"] = per_page
        if page is not None:
            params["page"] = page
        if cursor is not None:
            params["cursor"] = cursor
        if sort is not None:
            params["sort"] = sort
        if search is not None:
            params["search"] = search
        if sample is not None:
            params["sample"] = sample
        if seed is not None:
            params["seed"] = seed
        if select is not None:
            params["select"] = ",".join(select) if not isinstance(select, str) else select

        if self.settings.openalex_mailto:
            params["mailto"] = self.settings.openalex_mailto
        if self.settings.openalex_api_key:
            params["api_key"] = self.settings.openalex_api_key
        if extra_params:
            params.update(extra_params)

        return params

    def _save_raw_response(self, raw_output_path: Path, response_text: str) -> None:
        raw_output_path.parent.mkdir(parents=True, exist_ok=True)
        raw_output_path.write_text(response_text, encoding="utf-8")

    def list_entities(
        self,
        entity: str,
        *,
        filters: Mapping[str, FilterValue] | str | None = None,
        per_page: int = 25,
        page: int | None = None,
        cursor: str | None = None,
        sort: str | None = None,
        search: str | None = None,
        sample: int | None = None,
        seed: int | None = None,
        select: Sequence[str] | str | None = None,
        extra_params: Mapping[str, Any] | None = None,
        raw_output_path: Path | None = None,
    ) -> dict[str, Any]:
        """Request a list endpoint and optionally save the raw JSON response."""

        endpoint = entity.strip("/")
        url = f"{self.base_url}/{endpoint}"
        params = self._build_params(
            filters=filters,
            per_page=per_page,
            page=page,
            cursor=cursor,
            sort=sort,
            search=search,
            sample=sample,
            seed=seed,
            select=select,
            extra_params=extra_params,
        )

        try:
            response = self.session.get(url, params=params, timeout=self.timeout_seconds)
            response.raise_for_status()
        except requests.HTTPError as exc:
            message = self._extract_error_message(response=exc.response)
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            raise OpenAlexHTTPError(
                f"OpenAlex request failed with HTTP {status_code} for {url}: {message}"
            ) from exc
        except requests.RequestException as exc:
            raise OpenAlexClientError(f"OpenAlex request failed for {url}: {exc}") from exc

        if raw_output_path is not None:
            self._save_raw_response(raw_output_path=raw_output_path, response_text=response.text)

        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise OpenAlexClientError(f"OpenAlex returned invalid JSON for {url}.") from exc

    def list_works(self, **kwargs: Any) -> dict[str, Any]:
        """Convenience wrapper for the `/works` endpoint."""

        return self.list_entities("works", **kwargs)

    def list_topics(self, **kwargs: Any) -> dict[str, Any]:
        """Convenience wrapper for the `/topics` endpoint."""

        return self.list_entities("topics", **kwargs)

    @staticmethod
    def _extract_error_message(response: requests.Response | None) -> str:
        if response is None:
            return "No response body returned."

        try:
            payload = response.json()
        except ValueError:
            return response.text.strip()[:300] or "No error body returned."

        if isinstance(payload, dict):
            for key in ("message", "error", "detail"):
                value = payload.get(key)
                if value:
                    return str(value)

        return json.dumps(payload)[:300]

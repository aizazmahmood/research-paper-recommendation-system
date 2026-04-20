"""Text reconstruction helpers for OpenAlex metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def reconstruct_abstract_text(
    abstract_inverted_index: Mapping[str, Sequence[int]] | None,
) -> str | None:
    """Rebuild readable abstract text from OpenAlex `abstract_inverted_index`."""

    if not abstract_inverted_index:
        return None

    positioned_tokens: list[tuple[int, str]] = []
    for token, positions in abstract_inverted_index.items():
        for position in positions:
            if isinstance(position, int):
                positioned_tokens.append((position, token))

    if not positioned_tokens:
        return None

    ordered_tokens = [token for position, token in sorted(positioned_tokens, key=lambda item: item[0])]
    abstract_text = " ".join(ordered_tokens).strip()
    return abstract_text or None

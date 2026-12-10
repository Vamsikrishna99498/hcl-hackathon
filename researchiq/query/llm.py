"""The single LLM wrapper. All model calls go through complete_json (PRD FR-9)."""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def complete_json(
    system: str,
    user: str,
    schema: type[T],
    images: list[str] | None = None,
    max_tokens: int = 1500,
) -> T:
    """Call the LLM and parse its JSON output into schema. Timeout, 2 retries, one repair retry.

    Raises LLMUnavailable / LLMBadOutput.
    """
    raise NotImplementedError

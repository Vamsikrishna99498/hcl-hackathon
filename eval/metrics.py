"""Retrieval metrics. Pure functions, no project imports. Owner: P5."""

from __future__ import annotations


def source_matches(retrieved_id: str, expected_id: str) -> bool:
    """True if retrieved_id == expected_id or starts with expected_id + "-"."""
    raise NotImplementedError


def recall_at_k(retrieved: list[str], expected: list[str], k: int = 5) -> float:
    """Fraction of expected sources matched in the top k retrieved ids."""
    raise NotImplementedError


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """1 / rank of the first retrieved id matching any expected source; 0 if none."""
    raise NotImplementedError


def mean(values: list[float]) -> float:
    """Arithmetic mean; 0.0 for an empty list."""
    raise NotImplementedError

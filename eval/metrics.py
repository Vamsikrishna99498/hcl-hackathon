"""Retrieval metrics. Pure functions, no project imports. Owner: P5.

Source ids are matched by prefix at id-segment boundaries: an expected id of
"P3-p5" (page level) matches retrieved chunk "P3-p5-c2", but not "P3-p50-c1".
"""

from __future__ import annotations


def source_matches(retrieved_id: str, expected_id: str) -> bool:
    """True if retrieved_id == expected_id or starts with expected_id + "-"."""
    if not retrieved_id or not expected_id:
        return False
    return retrieved_id == expected_id or retrieved_id.startswith(expected_id + "-")


def recall_at_k(retrieved: list[str], expected: list[str], k: int = 5) -> float:
    """Fraction of expected sources matched by any of the first k retrieved ids.

    Convention: an empty ``expected`` list returns 1.0 (nothing to find, nothing
    missed). run_eval.py excludes such questions from retrieval means anyway, so
    this value never inflates reported Recall@5.
    """
    if not expected:
        return 1.0
    top = retrieved[: max(k, 0)]
    found = sum(1 for e in expected if any(source_matches(r, e) for r in top))
    return found / len(expected)


def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float:
    """1 / rank of the first retrieved id matching any expected source; 0 if none."""
    for rank, r in enumerate(retrieved, start=1):
        if any(source_matches(r, e) for e in expected):
            return 1.0 / rank
    return 0.0


def mean(values: list[float]) -> float:
    """Arithmetic mean; 0.0 for an empty list."""
    if not values:
        return 0.0
    return sum(values) / len(values)

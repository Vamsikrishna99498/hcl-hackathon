"""Retrieval metrics (eval/metrics.py): prefix matching, k cut-off, empty lists."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from metrics import mean, recall_at_k, reciprocal_rank, source_matches  # noqa: E402


# ---------------------------------------------------------------- source_matches
@pytest.mark.parametrize(
    ("retrieved", "expected"),
    [
        ("P3-p5-c2", "P3-p5"),
        ("P3-p5", "P3-p5"),
        ("P3-fig2", "P3-fig2"),
        ("P3-p5-c2", "P3-p5-c2"),
        ("P3-p5-c2", "P3"),
    ],
)
def test_source_matches_positive(retrieved: str, expected: str) -> None:
    assert source_matches(retrieved, expected)


@pytest.mark.parametrize(
    ("retrieved", "expected"),
    [
        ("P3-p50-c1", "P3-p5"),  # page 50 is not page 5
        ("P3-fig21", "P3-fig2"),
        ("P30-p5-c1", "P3-p5"),
        ("P3-p5", "P3-p5-c2"),  # less specific retrieved id does not match
        ("P4-p5-c2", "P3-p5"),
        ("", "P3-p5"),
        ("P3-p5-c2", ""),
    ],
)
def test_source_matches_negative(retrieved: str, expected: str) -> None:
    assert not source_matches(retrieved, expected)


# ---------------------------------------------------------------- recall_at_k
def test_recall_all_found() -> None:
    assert recall_at_k(["P3-p5-c2", "P1-fig1"], ["P3-p5", "P1-fig1"]) == 1.0


def test_recall_partial() -> None:
    assert recall_at_k(["P3-p5-c2", "P2-p1-c0"], ["P3-p5", "P1-fig1"]) == 0.5


def test_recall_none_found() -> None:
    assert recall_at_k(["P2-p1-c0"], ["P3-p5"]) == 0.0


def test_recall_respects_k_cutoff() -> None:
    retrieved = ["P9-p1-c0", "P9-p2-c0", "P9-p3-c0", "P9-p4-c0", "P9-p5-c0", "P3-p5-c2"]
    assert recall_at_k(retrieved, ["P3-p5"], k=5) == 0.0
    assert recall_at_k(retrieved, ["P3-p5"], k=6) == 1.0


def test_recall_prefix_boundary() -> None:
    assert recall_at_k(["P3-p50-c1"], ["P3-p5"]) == 0.0


def test_recall_duplicate_matches_count_once() -> None:
    assert recall_at_k(["P3-p5-c1", "P3-p5-c2"], ["P3-p5", "P1-p1"]) == 0.5


def test_recall_empty_retrieved() -> None:
    assert recall_at_k([], ["P3-p5"]) == 0.0


def test_recall_empty_expected_is_one() -> None:
    assert recall_at_k(["P3-p5-c2"], []) == 1.0
    assert recall_at_k([], []) == 1.0


# ---------------------------------------------------------------- reciprocal_rank
def test_rr_first() -> None:
    assert reciprocal_rank(["P3-p5-c2", "P1-p1-c0"], ["P3-p5"]) == 1.0


def test_rr_third() -> None:
    assert reciprocal_rank(["P1-p1-c0", "P2-p2-c0", "P3-p5-c2"], ["P3-p5"]) == pytest.approx(1 / 3)


def test_rr_uses_first_match_of_any_expected() -> None:
    assert reciprocal_rank(["P1-p1-c0", "P2-fig1", "P3-p5-c2"], ["P3-p5", "P2-fig1"]) == 0.5


def test_rr_no_match() -> None:
    assert reciprocal_rank(["P3-p50-c1"], ["P3-p5"]) == 0.0


def test_rr_empty_lists() -> None:
    assert reciprocal_rank([], ["P3-p5"]) == 0.0
    assert reciprocal_rank(["P3-p5-c1"], []) == 0.0


# ---------------------------------------------------------------- mean
def test_mean() -> None:
    assert mean([1.0, 0.0, 0.5]) == 0.5


def test_mean_empty() -> None:
    assert mean([]) == 0.0

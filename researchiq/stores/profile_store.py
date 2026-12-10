"""Paper profiles and the benchmark table. Owner: P2."""

from __future__ import annotations

from researchiq.schemas import BenchmarkRow, PaperProfile


def save_profile(profile: PaperProfile) -> None:
    """Persist a profile to settings.PROFILES_DIR/<paper_id>.json."""
    raise NotImplementedError


def get_profile(paper_id: str) -> PaperProfile | None:
    """Profile of one paper. Stub: returns None."""
    return None


def all_profiles() -> list[PaperProfile]:
    """All paper profiles. Stub: returns no results."""
    return []


def benchmark_table() -> list[BenchmarkRow]:
    """Every reported result, one row per (paper, result). Stub: returns no results."""
    return []

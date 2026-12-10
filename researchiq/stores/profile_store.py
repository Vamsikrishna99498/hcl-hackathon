"""Paper profiles and the benchmark table. Owner: P2.

One JSON file per paper: settings.PROFILES_DIR/<paper_id>.json. Paths are read from
`settings` at call time so tests can monkeypatch them.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from pydantic import ValidationError

from researchiq.config import settings
from researchiq.schemas import BenchmarkRow, PaperProfile

log = logging.getLogger("researchiq.profile_store")

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _path(paper_id: str) -> Path | None:
    if not _SAFE_ID.match(paper_id or ""):
        return None
    return Path(settings.PROFILES_DIR) / f"{paper_id}.json"


def normalize_benchmark(name: str) -> str:
    """'Natural Questions' / 'natural-questions' -> 'naturalquestions'."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def save_profile(profile: PaperProfile) -> None:
    """Persist a profile to settings.PROFILES_DIR/<paper_id>.json (replaces)."""
    path = _path(profile.paper_id)
    if path is None:
        raise ValueError("invalid paper_id")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(profile.model_dump_json(indent=1), encoding="utf-8")
    tmp.replace(path)


def get_profile(paper_id: str) -> PaperProfile | None:
    """Profile of one paper, or None if missing/unreadable."""
    path = _path(paper_id)
    if path is None or not path.is_file():
        return None
    try:
        return PaperProfile.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, ValidationError):
        log.warning("profile_store: unreadable profile paper=%s", paper_id)
        return None


def _sort_key(paper_id: str) -> tuple[int, str]:
    m = re.match(r"^P(\d+)$", paper_id)
    return (int(m.group(1)), "") if m else (10**9, paper_id)


def all_profiles() -> list[PaperProfile]:
    """All paper profiles, sorted by paper_id (P2 before P10)."""
    d = Path(settings.PROFILES_DIR)
    if not d.is_dir():
        return []
    profiles = [p for f in d.glob("*.json") if (p := get_profile(f.stem)) is not None]
    return sorted(profiles, key=lambda p: _sort_key(p.paper_id))


def benchmark_table() -> list[BenchmarkRow]:
    """Every reported result, one row per (paper, result); benchmark names normalised."""
    rows: list[BenchmarkRow] = []
    for profile in all_profiles():
        for r in profile.results:
            norm = normalize_benchmark(r.benchmark)
            if norm:
                rows.append(BenchmarkRow(paper_id=profile.paper_id, result=r.model_copy(update={"benchmark": norm})))
    return rows

"""Paper catalogue (data/catalogue.csv) loading and paper-name matching.

The catalogue is trusted project data (written by the team), not paper text.
"""

from __future__ import annotations

import csv
import logging
import re
from functools import lru_cache
from pathlib import Path

from pydantic import ValidationError
from rapidfuzz import fuzz

from researchiq.config import settings
from researchiq.schemas import PaperMeta

log = logging.getLogger("researchiq.catalogue")

SHORT_NAME_MIN_SCORE = 90
TITLE_MIN_SCORE = 85
EXACT_ONLY_MAX_LEN = 4  # short names this short ("RAG") must match exactly, never fuzzily

_PAPER_ID = re.compile(r"\bP\d+\b")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")
_BOOL = {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False}


def _parse_bool(value: str) -> bool:
    key = (value or "").strip().lower()
    if key not in _BOOL:
        raise ValueError(f"bad boolean {value!r}")
    return _BOOL[key]


@lru_cache(maxsize=4)
def _load(path: Path) -> tuple[PaperMeta, ...]:
    if not path.is_file():
        log.info("catalogue not found path=%s", path)
        return ()
    rows: list[PaperMeta] = []
    try:
        with path.open(newline="", encoding="utf-8") as fh:
            for line_no, raw in enumerate(csv.DictReader(fh), start=2):
                try:
                    data = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
                    data["is_foundational"] = _parse_bool(data.get("is_foundational", ""))
                    data["has_visuals"] = _parse_bool(data.get("has_visuals", ""))
                    rows.append(PaperMeta(**data))
                except (ValidationError, ValueError, TypeError) as exc:
                    log.warning("catalogue row skipped line=%d reason=%s", line_no, type(exc).__name__)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        log.error("catalogue unreadable type=%s", type(exc).__name__)
        return ()
    return tuple(rows)


def load_catalogue() -> list[PaperMeta]:
    """Load data/catalogue.csv as PaperMeta rows. Missing file -> []; bad rows are skipped and logged."""
    return list(_load(Path(settings.CATALOGUE_PATH)))


def clear_cache() -> None:
    """Forget the cached catalogue (used by tests and after the catalogue file changes)."""
    _load.cache_clear()


def _words(text: str) -> list[tuple[int, int, str]]:
    """(start, end, lowercased word) for every word in text."""
    return [(m.start(), m.end(), m.group(0).lower()) for m in _WORD.finditer(text)]


def _key(words: list[str]) -> str:
    """Comparison key: hyphens count as spaces, so "Self-RAG" == "self rag"."""
    return " ".join(words).replace("-", " ")


def _first_fuzzy_hit(phrase: str, words: list[tuple[int, int, str]], min_score: int) -> tuple[int, int] | None:
    """(start, end) of the first word window matching phrase with score >= min_score, else None.

    Windows are whole words (word-boundary-ish), same word count as the phrase (+/- 1).
    """
    phrase_words = [w for _, _, w in _words(phrase)]
    if not phrase_words:
        return None
    target = _key(phrase_words)
    n = len(phrase_words)
    exact_only = len(target) <= EXACT_ONLY_MAX_LEN
    for i in range(len(words)):
        for size in (n, n - 1, n + 1):
            if size < 1 or i + size > len(words):
                continue
            window = _key([w for _, _, w in words[i : i + size]])
            if window == target or (not exact_only and fuzz.ratio(window, target) >= min_score):
                return words[i][0], words[i + size - 1][1]
    return None


def match_papers(text: str) -> list[str]:
    """Return paper_ids mentioned in text, in order of first mention, without duplicates.

    Matches explicit ids ("P3"), short names (fuzzy, score >= 90) and titles (fuzzy, score >= 85).
    """
    if not text:
        return []
    catalogue = load_catalogue()
    known = {p.paper_id for p in catalogue}
    hits: list[tuple[int, int, str]] = []
    for m in _PAPER_ID.finditer(text):
        if not known or m.group(0) in known:
            hits.append((m.start(), m.end(), m.group(0)))
    words = _words(text)
    for paper in catalogue:
        for phrase, score in ((paper.short_name, SHORT_NAME_MIN_SCORE), (paper.title, TITLE_MIN_SCORE)):
            span = _first_fuzzy_hit(phrase, words, score)
            if span is not None:
                hits.append((span[0], span[1], paper.paper_id))
    # Drop a hit that sits inside a longer hit for another paper ("rag" inside "self rag").
    hits = [
        h
        for h in hits
        if not any(o[2] != h[2] and o[0] <= h[0] and h[1] <= o[1] and (o[1] - o[0]) > (h[1] - h[0]) for o in hits)
    ]
    seen: set[str] = set()
    result: list[str] = []
    for _, _, pid in sorted(hits, key=lambda h: h[0]):
        if pid not in seen:
            seen.add(pid)
            result.append(pid)
    return result

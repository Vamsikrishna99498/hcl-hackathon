"""Figure / table cards. Owner: P2.

Cards are stored as JSON, one file per paper: settings.FIGURES_DIR/cards/<paper_id>.json.
Paths are read from `settings` at call time so tests can monkeypatch them.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from pydantic import ValidationError
from rapidfuzz import fuzz

from researchiq.config import settings
from researchiq.schemas import FigureCard

log = logging.getLogger("researchiq.figure_store")

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_LABEL_RE = re.compile(r"^\s*(fig(?:ure)?s?|tab(?:le)?s?)\s*\.?\s*(\d+)\s*$", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "is", "are", "what", "which", "how",
    "does", "do", "show", "shows", "figure", "fig", "table", "paper", "with", "by", "this", "that", "it",
}


def _cards_dir() -> Path:
    return Path(settings.FIGURES_DIR) / "cards"


def _path(paper_id: str) -> Path | None:
    if not _SAFE_ID.match(paper_id or ""):
        return None
    return _cards_dir() / f"{paper_id}.json"


def save_cards(paper_id: str, cards: list[FigureCard]) -> None:
    """Persist a paper's cards as JSON (replaces any previous cards for that paper)."""
    path = _path(paper_id)
    if path is None:
        raise ValueError("invalid paper_id")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [c.model_dump(mode="json") for c in cards]
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def _load(paper_id: str) -> list[FigureCard]:
    path = _path(paper_id)
    if path is None or not path.is_file():
        return []
    try:
        return [FigureCard.model_validate(d) for d in json.loads(path.read_text(encoding="utf-8"))]
    except (OSError, ValueError, ValidationError):
        log.warning("figure_store: unreadable cards file paper=%s", paper_id)
        return []


def _load_all() -> list[FigureCard]:
    d = _cards_dir()
    if not d.is_dir():
        return []
    cards: list[FigureCard] = []
    for f in sorted(d.glob("*.json")):
        cards.extend(_load(f.stem))
    return cards


def normalize_label(label: str) -> tuple[str, str] | None:
    """'Fig. 3' / 'figure 3' / 'Table 2' -> ('fig', '3') / ('tab', '2'); None if not a label."""
    m = _LABEL_RE.match(label or "")
    if not m:
        return None
    return ("tab" if m.group(1).lower().startswith("tab") else "fig", str(int(m.group(2))))


def get_figure(paper_id: str, label: str) -> FigureCard | None:
    """Look up a card by label like "Figure 3" / "fig. 3" / "Table 2" (case-insensitive) or by card id."""
    cards = _load(paper_id)
    norm = normalize_label(label)
    wanted = f"{paper_id}-{norm[0]}{norm[1]}" if norm else (label or "").strip()
    for card in cards:
        if card.id == wanted:
            return card
    return None


def list_figures(paper_id: str, kind: str | None = None) -> list[FigureCard]:
    """All cards of a paper in document order, optionally of one kind."""
    return [c for c in _load(paper_id) if kind is None or c.kind == kind]


def _words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOP and len(w) > 1}


def search_figures(query: str, paper_id: str | None = None, k: int = 3) -> list[FigureCard]:
    """Keyword + fuzzy search over label, caption and description (no embeddings). Best first."""
    cards = _load(paper_id) if paper_id else _load_all()
    q_words = _words(query or "")
    if not cards or not q_words:
        return []
    scored: list[tuple[float, int, FigureCard]] = []
    for i, card in enumerate(cards):
        text = f"{card.label} {card.caption} {card.description}"
        overlap = len(q_words & _words(text)) / len(q_words)
        fuzzy = fuzz.token_set_ratio(query.lower(), text.lower()) / 100
        if overlap == 0 and fuzzy < 0.6:
            continue
        scored.append((0.7 * overlap + 0.3 * fuzzy, -i, card))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [c for _, _, c in scored[: max(k, 0)]]

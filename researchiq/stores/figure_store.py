"""Figure / table cards. Owner: P2."""

from __future__ import annotations

from researchiq.schemas import FigureCard


def save_cards(paper_id: str, cards: list[FigureCard]) -> None:
    """Persist a paper's cards as JSON (replaces any previous cards for that paper)."""
    raise NotImplementedError


def get_figure(paper_id: str, label: str) -> FigureCard | None:
    """Look up a card by label like "Figure 3" / "Table 2". Stub: returns None."""
    return None


def search_figures(query: str, paper_id: str | None = None, k: int = 3) -> list[FigureCard]:
    """Search figure cards by caption/description. Stub: returns no results."""
    return []


def list_figures(paper_id: str, kind: str | None = None) -> list[FigureCard]:
    """All cards of a paper, optionally of one kind. Stub: returns no results."""
    return []

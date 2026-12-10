"""Paper catalogue (data/catalogue.csv) loading and paper-name matching."""

from __future__ import annotations

from researchiq.schemas import PaperMeta


def load_catalogue() -> list[PaperMeta]:
    """Load data/catalogue.csv as PaperMeta rows."""
    raise NotImplementedError


def match_papers(text: str) -> list[str]:
    """Fuzzy-match titles / short names / "P3" in text to paper_ids."""
    raise NotImplementedError

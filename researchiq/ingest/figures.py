"""Figure / table cards from a PDF (PRD FR-3, figure part)."""

from __future__ import annotations

from pathlib import Path

from researchiq.schemas import FigureCard


def extract_figures(pdf_path: Path, paper_id: str, use_llm: bool = True) -> list[FigureCard]:
    """Find captions, crop figure/table regions to PNG, collect referring paragraphs; describe with the VLM if use_llm."""
    raise NotImplementedError

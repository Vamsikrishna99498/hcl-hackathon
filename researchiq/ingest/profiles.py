"""Paper profiles: one LLM call per paper over selected sections (PRD FR-4)."""

from __future__ import annotations

from researchiq.schemas import Chunk, PaperProfile


def build_profile(paper_id: str, chunks: list[Chunk]) -> PaperProfile | None:
    """Build a cited PaperProfile from the paper's chunks; None if the LLM output is unusable."""
    raise NotImplementedError

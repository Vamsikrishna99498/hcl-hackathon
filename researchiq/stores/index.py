"""Hybrid chunk index: Chroma vectors + BM25, fused with RRF. Owner: P2."""

from __future__ import annotations

from researchiq.schemas import Chunk, FigureCard, ScoredChunk


def build_index(chunks: list[Chunk], cards: list[FigureCard]) -> None:
    """Build and persist the vector + BM25 index."""
    raise NotImplementedError


def search(
    query: str,
    k: int = 8,
    paper_ids: list[str] | None = None,
    types: list[str] | None = None,
) -> list[ScoredChunk]:
    """Hybrid BM25 + vector search with RRF fusion. Stub: returns no results."""
    return []


def get_chunks(ids: list[str]) -> list[Chunk]:
    """Fetch chunks by id. Stub: returns no results."""
    return []


def get_paper_chunks(paper_id: str, sections: list[str] | None = None) -> list[Chunk]:
    """All chunks of a paper, optionally filtered by section. Stub: returns no results."""
    return []

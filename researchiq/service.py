"""The ONLY entry point the UI and eval call."""

from __future__ import annotations

from pathlib import Path

from researchiq.schemas import Answer, IngestReport


def answer_question(question: str) -> Answer:
    """Trust gate -> route -> workflow -> output gate. Never raises: errors become an Answer with a safe message."""
    raise NotImplementedError


def ingest(paths: list[Path], use_llm: bool = True) -> IngestReport:
    """Ingest PDFs into the stores (wraps ingest.pipeline.ingest_paths)."""
    raise NotImplementedError

"""Shared prompt builder: the ONLY way paper-derived text enters a prompt (CLAUDE.md rule 1)."""

from __future__ import annotations

from researchiq.schemas import SourceItem


def build_messages(task: str, question: str, sources: list[SourceItem]) -> tuple[str, str]:
    """Return (system, user). System holds the untrusted-content rule; sources are wrapped in <source> tags."""
    raise NotImplementedError

"""W1 Ask (modes: answer, evidence_check). Owner: P3."""

from __future__ import annotations

from researchiq.schemas import AnswerDraft, Route


def run(question: str, route: Route) -> AnswerDraft:
    """Answer the question from store evidence; return an AnswerDraft listing every evidence id shown."""
    raise NotImplementedError

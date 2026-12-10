"""Output gate: citation check, claim labels, abstain rule (PRD FR-8)."""

from __future__ import annotations

from researchiq.schemas import Answer, AnswerDraft, Route


def finalize(draft: AnswerDraft, route: Route) -> Answer:
    """Drop invalid citations, downgrade uncited findings, set evidence status; return the final Answer."""
    raise NotImplementedError

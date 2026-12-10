"""Output gate: citation check, claim labels, abstain rule (PRD FR-8, CLAUDE.md rule 6).

- Citation ids not in draft.evidence_ids are removed (from claims and from conflicts).
- A paper_finding left without a valid citation is downgraded to model_interpretation.
- No claim with a valid citation, or best retrieval score below settings.MIN_TOP_SCORE
  -> evidence_status = "insufficient" with missing_info. Insufficient is never upgraded.
"""

from __future__ import annotations

import logging

from researchiq.config import settings
from researchiq.schemas import Answer, AnswerDraft, Claim, Conflict, Route

log = logging.getLogger("researchiq.output_gate")

MSG_NO_CITED_CLAIMS = (
    "The retrieved passages did not support any claim with a citation. The papers may not cover this "
    "question; try naming a specific paper, figure or table, or rephrasing."
)
MSG_LOW_SCORE = (
    "The best matching passages scored below the relevance threshold, so the collection probably does not "
    "cover this question directly."
)


def _valid(ids: list[str], allowed: set[str]) -> list[str]:
    """Keep only allowed ids, in order, without duplicates."""
    out: list[str] = []
    for i in ids:
        if i in allowed and i not in out:
            out.append(i)
    return out


def finalize(draft: AnswerDraft, route: Route) -> Answer:
    """Drop invalid citations, downgrade uncited findings, set evidence status; return the final Answer."""
    allowed = set(draft.evidence_ids)
    removed = 0
    claims: list[Claim] = []
    for claim in draft.claims:
        cites = _valid(claim.citations, allowed)
        removed += len(claim.citations) - len(cites)
        kind = claim.kind
        if kind == "paper_finding" and not cites:
            kind = "model_interpretation"
        claims.append(Claim(text=claim.text, kind=kind, citations=cites))

    conflicts: list[Conflict] = []
    for conflict in draft.conflicts:
        sources = _valid(conflict.sources, allowed)
        removed += len(conflict.sources) - len(sources)
        if sources:
            conflicts.append(Conflict(topic=conflict.topic, sources=sources, note=conflict.note))

    status = draft.evidence_status
    missing = draft.missing_info
    low_score = draft.top_score is not None and draft.top_score < settings.MIN_TOP_SCORE
    no_cited = not any(c.citations for c in claims)
    if low_score or no_cited:
        status = "insufficient"
        if not missing:
            missing = MSG_LOW_SCORE if low_score else MSG_NO_CITED_CLAIMS
    elif status == "insufficient" and not missing:
        missing = MSG_NO_CITED_CLAIMS

    if removed:
        log.warning("output gate removed %d invalid citation ids", removed)
    return Answer(
        answer=draft.answer,
        claims=claims,
        evidence_status=status,
        missing_info=missing,
        conflicts=conflicts,
        table=draft.table,
        route=route,
    )

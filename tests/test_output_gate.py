"""Output gate: citation filtering, downgrade, abstain rule, conflicts."""

from __future__ import annotations

from dataclasses import replace

import pytest

from researchiq import output_gate
from researchiq.config import settings
from researchiq.schemas import Answer, AnswerDraft, Claim, Conflict, Route

ROUTE = Route(workflow="ask", mode="answer", confidence=0.9)


def _draft(**kw) -> AnswerDraft:
    base = dict(
        answer="Self-RAG uses reflection tokens.",
        claims=[Claim(text="Self-RAG uses reflection tokens.", kind="paper_finding", citations=["P1-p3-c2"])],
        evidence_status="sufficient",
        evidence_ids=["P1-p3-c2", "P1-fig1", "P2-p4-c1"],
    )
    base.update(kw)
    return AnswerDraft(**base)


def test_valid_draft_passes_through() -> None:
    ans = output_gate.finalize(_draft(table=[{"a": 1}]), ROUTE)
    assert isinstance(ans, Answer)
    assert ans.evidence_status == "sufficient"
    assert ans.claims[0].kind == "paper_finding" and ans.claims[0].citations == ["P1-p3-c2"]
    assert ans.route == ROUTE and ans.table == [{"a": 1}]
    assert ans.missing_info is None


def test_invented_citations_removed() -> None:
    claims = [Claim(text="x", kind="paper_finding", citations=["P1-p3-c2", "P9-p1-c1", "P1-p3-c2", "ignore me"])]
    ans = output_gate.finalize(_draft(claims=claims), ROUTE)
    assert ans.claims[0].citations == ["P1-p3-c2"]
    assert ans.claims[0].kind == "paper_finding"


def test_uncited_finding_downgraded() -> None:
    claims = [
        Claim(text="cited", kind="paper_finding", citations=["P1-fig1"]),
        Claim(text="fake cite", kind="paper_finding", citations=["P7-p1-c1"]),
        Claim(text="none", kind="paper_finding", citations=[]),
        Claim(text="idea", kind="ai_suggestion", citations=[]),
    ]
    ans = output_gate.finalize(_draft(claims=claims), ROUTE)
    assert [c.kind for c in ans.claims] == ["paper_finding", "model_interpretation", "model_interpretation", "ai_suggestion"]
    assert ans.evidence_status == "sufficient"


def test_no_cited_claims_is_insufficient() -> None:
    claims = [Claim(text="made up", kind="paper_finding", citations=["P5-p2-c1"])]
    ans = output_gate.finalize(_draft(claims=claims), ROUTE)
    assert ans.evidence_status == "insufficient"
    assert ans.missing_info
    assert ans.claims[0].kind == "model_interpretation"


def test_no_claims_is_insufficient_and_keeps_draft_missing_info() -> None:
    ans = output_gate.finalize(_draft(claims=[], missing_info="No paper reports latency."), ROUTE)
    assert ans.evidence_status == "insufficient"
    assert ans.missing_info == "No paper reports latency."


def test_low_top_score_is_insufficient(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(output_gate, "settings", replace(settings, MIN_TOP_SCORE=0.5))
    ans = output_gate.finalize(_draft(top_score=0.2), ROUTE)
    assert ans.evidence_status == "insufficient"
    assert ans.missing_info == output_gate.MSG_LOW_SCORE
    ok = output_gate.finalize(_draft(top_score=0.7), ROUTE)
    assert ok.evidence_status == "sufficient"
    none_score = output_gate.finalize(_draft(top_score=None), ROUTE)
    assert none_score.evidence_status == "sufficient"


def test_never_upgrades_insufficient() -> None:
    ans = output_gate.finalize(_draft(evidence_status="insufficient"), ROUTE)
    assert ans.evidence_status == "insufficient"
    assert ans.missing_info
    partial = output_gate.finalize(_draft(evidence_status="partial", missing_info="m"), ROUTE)
    assert partial.evidence_status == "partial" and partial.missing_info == "m"


def test_conflicts_filtered() -> None:
    conflicts = [
        Conflict(topic="PopQA", sources=["P1-fig1", "P2-tab9", "P2-p4-c1"], note="differs"),
        Conflict(topic="invented", sources=["P8-tab1"], note="fake"),
    ]
    ans = output_gate.finalize(_draft(conflicts=conflicts), ROUTE)
    assert len(ans.conflicts) == 1
    assert ans.conflicts[0].sources == ["P1-fig1", "P2-p4-c1"]


def test_does_not_mutate_draft() -> None:
    draft = _draft(claims=[Claim(text="x", kind="paper_finding", citations=["bad"])])
    output_gate.finalize(draft, ROUTE)
    assert draft.claims[0].citations == ["bad"] and draft.claims[0].kind == "paper_finding"

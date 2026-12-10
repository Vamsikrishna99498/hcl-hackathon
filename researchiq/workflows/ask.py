"""W1 Ask (modes: answer, evidence_check). Owner: P3.

Retrieve top chunks, then ONE LLM call that splits the question into sub-questions,
marks each covered / partial / not_covered with chunk ids, answers only the covered
parts as cited claims and says specifically what is missing.

Collection-wide questions (overview, limitations, conflicts) also arrive here, so for
those we widen retrieval with a few limitation/conclusion chunks per paper.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel

from researchiq.query import llm, prompt_builder
from researchiq.schemas import AnswerDraft, Claim, Route, SourceItem
from researchiq.stores import index, profile_store

TOP_K = 8
PER_PAPER_EXTRA = 2
MAX_SOURCES = 28

TASK_ANSWER = """Answer the question from the sources.
1. Split the question into its sub-questions (one if it is simple).
2. For each sub-question set status: "covered" (sources answer it), "partial" (sources answer part of it) or "not_covered", and list the source ids that support it.
3. Write claims ONLY for covered or partial parts. kind "paper_finding" = directly stated in a source and MUST cite its ids; "model_interpretation" = your reading across sources (cite what it rests on); "ai_suggestion" = your own idea, no citation needed.
4. "answer": a short direct answer built from the claims.
5. "missing_info": say specifically what the sources do not contain (null if nothing is missing)."""

TASK_EVIDENCE_CHECK = """Judge whether the sources contain enough evidence to answer the question. Do not answer beyond the sources.
1. Split the question into its sub-questions (one if it is simple).
2. For each sub-question set status: "covered", "partial" or "not_covered", and list the source ids that support it.
3. Write claims for what the sources DO establish. kind "paper_finding" = directly stated in a source and MUST cite its ids; "model_interpretation" = your reading across sources.
4. "answer": the sufficiency verdict, saying which parts are covered and which are not.
5. "missing_info": say specifically what evidence is missing (null if nothing is missing)."""

COLLECTION_RE = re.compile(
    r"\b(limitation|limitations|weakness|weaknesses|shortcoming|overview|summar|across|collection|"
    r"all (the )?papers|these papers|each paper|every paper|common|themes?|conflict|disagree|contradict|"
    r"future (work|direction)|open problems?|gaps?)",
    re.IGNORECASE,
)
LIMITATION_RE = re.compile(r"limitation|weakness|shortcoming|future|gap|open problem", re.IGNORECASE)
LIMITATION_SECTIONS = ["limitations", "limitation", "discussion", "conclusion", "conclusions", "future work"]
OVERVIEW_SECTIONS = ["abstract", "conclusion", "conclusions", "introduction"]

VERDICT = {
    "sufficient": "Verdict: the collection has enough evidence to answer this.",
    "partial": "Verdict: the collection only partly answers this.",
    "insufficient": "Verdict: the collection does not have enough evidence to answer this.",
}


class SubQuestion(BaseModel):
    question: str
    status: Literal["covered", "partial", "not_covered"]
    source_ids: list[str] = []


class AskOutput(BaseModel):
    """What the LLM returns for W1."""

    sub_questions: list[SubQuestion]
    answer: str
    claims: list[Claim] = []
    missing_info: str | None = None


def _status(subs: list[SubQuestion], claims: list[Claim]) -> Literal["sufficient", "partial", "insufficient"]:
    """All covered → sufficient; none covered/partial → insufficient; otherwise partial."""
    if not subs:
        return "partial" if claims else "insufficient"
    if all(s.status == "covered" for s in subs):
        return "sufficient"
    if all(s.status == "not_covered" for s in subs):
        return "insufficient"
    return "partial"


def _join_missing(note: str | None, missing: str | None) -> str | None:
    parts = [p.strip() for p in (note, missing) if p and p.strip()]
    return " ".join(parts) or None


def _collection_sources(question: str, route: Route, seen: set[str], hit_papers: list[str]) -> list[SourceItem]:
    """Up to PER_PAPER_EXTRA limitation/conclusion (or overview) chunks per paper."""
    papers = list(route.papers) or [p.paper_id for p in profile_store.all_profiles()] or hit_papers
    sections = LIMITATION_SECTIONS if LIMITATION_RE.search(question) else OVERVIEW_SECTIONS
    out: list[SourceItem] = []
    for pid in dict.fromkeys(papers):
        added = 0
        for chunk in index.get_paper_chunks(pid, sections):
            if added >= PER_PAPER_EXTRA:
                break
            if chunk.id in seen:
                continue
            seen.add(chunk.id)
            out.append(SourceItem(id=chunk.id, text=chunk.text, suspicious=chunk.suspicious))
            added += 1
    return out


def run(question: str, route: Route, note: str | None = None) -> AnswerDraft:
    """Answer from retrieved chunks; return an AnswerDraft listing every evidence id shown.

    `note` is set when another workflow hands the question back (e.g. "Figure/table not found");
    it is prepended to missing_info.
    """
    hits = index.search(question, k=TOP_K, paper_ids=route.papers or None)
    sources: list[SourceItem] = []
    seen: set[str] = set()
    for h in hits:
        if h.chunk.id not in seen:
            seen.add(h.chunk.id)
            sources.append(SourceItem(id=h.chunk.id, text=h.chunk.text, suspicious=h.chunk.suspicious))
    top_score = max((h.score for h in hits), default=None)

    if not sources:
        return AnswerDraft(
            answer="I could not find any passages in the collection that address this question.",
            claims=[],
            evidence_status="insufficient",
            missing_info=_join_missing(note, "No relevant passages were retrieved from the indexed papers."),
            evidence_ids=[],
            top_score=None,
        )

    if COLLECTION_RE.search(question):
        hit_papers = [h.chunk.paper_id for h in hits]
        sources += _collection_sources(question, route, seen, hit_papers)
        sources = sources[:MAX_SOURCES]

    evidence_check = route.mode == "evidence_check"
    task = TASK_EVIDENCE_CHECK if evidence_check else TASK_ANSWER
    system, user = prompt_builder.build_messages(task, question, sources)
    out = llm.complete_json(system, user, AskOutput, max_tokens=1800)

    status = _status(out.sub_questions, out.claims)
    answer = out.answer.strip()
    if evidence_check:
        answer = f"{VERDICT[status]} {answer}".strip()
    missing = out.missing_info
    if status != "sufficient" and not (missing and missing.strip()):
        uncovered = [s.question for s in out.sub_questions if s.status != "covered"]
        if uncovered:
            missing = "Not fully covered by the sources: " + "; ".join(uncovered)
    return AnswerDraft(
        answer=answer,
        claims=out.claims,
        evidence_status=status,
        missing_info=_join_missing(note, missing),
        evidence_ids=[s.id for s in sources],
        top_score=top_score,
    )

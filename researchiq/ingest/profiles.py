"""Paper profiles: one LLM call per paper over selected sections (PRD FR-4).

Only chunks from key sections (abstract, introduction, method, results, limitations, conclusion...)
are sent, capped at MAX_CHARS, never the whole paper. Every field must cite one of the given
chunk ids; fields citing anything else are dropped after the call.
"""

from __future__ import annotations

import logging
import re

from pydantic import BaseModel

from researchiq.errors import LLMBadOutput, LLMUnavailable
from researchiq.query import llm, prompt_builder
from researchiq.schemas import Chunk, Cited, Limitation, PaperProfile, Result, SourceItem

log = logging.getLogger("researchiq.profiles")

MAX_CHARS = 12_000
MAX_CHUNK_CHARS = 2_500
FALLBACK_CHUNKS = 8

# (category, pattern on the section title), in priority order
SECTION_GROUPS: list[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"abstract", re.I)),
    ("introduction", re.compile(r"introduction", re.I)),
    ("method", re.compile(r"method|approach|model|framework|architecture", re.I)),
    ("results", re.compile(r"experiment|result|evaluation", re.I)),
    ("limitations", re.compile(r"limitation|discussion", re.I)),
    ("conclusion", re.compile(r"conclusion", re.I)),
]

PROFILE_TASK = """Build a structured profile of ONE research paper from the sources, which are chunks of that paper.
Rules:
- Every "src" field MUST be exactly one of the source ids given (e.g. the id attribute of a <source> tag).
  Never invent ids. If no source supports an item, leave the item out.
- problem: the problem the paper addresses; approach: its proposed method, in 1-3 sentences each.
- datasets: names of datasets/benchmarks used.
- results: only numbers stated in the sources (benchmark, metric, value, optional setting such as model size).
  Never compute or guess numbers.
- limitations: explicit=true ONLY when the authors themselves state the limitation; otherwise explicit=false.
- key_claims: up to 5 main claims of the paper.
- architecture_figures: ids of figures that show the method's architecture, written as
  "{paper_id}-fig<N>" for "Figure N" mentioned in the sources; empty list if none."""


class ProfileDraft(BaseModel):
    """What the LLM returns; mirrors PaperProfile without paper_id."""

    problem: Cited
    approach: Cited
    architecture_figures: list[str] = []
    datasets: list[str] = []
    results: list[Result] = []
    limitations: list[Limitation] = []
    key_claims: list[Cited] = []


def _category(section: str | None) -> int | None:
    if not section:
        return None
    for i, (_, pat) in enumerate(SECTION_GROUPS):
        if pat.search(section):
            return i
    return None


def select_chunks(chunks: list[Chunk], max_chars: int = MAX_CHARS) -> list[Chunk]:
    """Pick chunks from key sections, round-robin across section groups, up to max_chars; document order."""
    text_chunks = [c for c in chunks if c.type == "text" and c.text.strip()] or [c for c in chunks if c.text.strip()]
    groups: list[list[Chunk]] = [[] for _ in SECTION_GROUPS]
    for c in text_chunks:
        cat = _category(c.section)
        if cat is not None:
            groups[cat].append(c)
    if not any(groups):
        groups = [text_chunks[:FALLBACK_CHUNKS]]

    chosen: list[Chunk] = []
    total = 0
    cursors = [0] * len(groups)
    progress = True
    while progress:
        progress = False
        for gi, group in enumerate(groups):
            if cursors[gi] >= len(group):
                continue
            c = group[cursors[gi]]
            cursors[gi] += 1
            progress = True
            size = min(len(c.text), MAX_CHUNK_CHARS)
            if total + size > max_chars:
                continue
            chosen.append(c)
            total += size
    order = {c.id: i for i, c in enumerate(chunks)}
    return sorted(chosen, key=lambda c: order[c.id])


def _clean_figs(paper_id: str, figs: list[str]) -> list[str]:
    out: list[str] = []
    pat = re.compile(rf"^{re.escape(paper_id)}-fig\d+$")
    for f in figs:
        f = f.strip()
        m = re.match(r"^(?:fig(?:ure)?\.?)\s*(\d+)$", f, re.I)
        if m:
            f = f"{paper_id}-fig{int(m.group(1))}"
        if pat.match(f) and f not in out:
            out.append(f)
    return out


def build_profile(paper_id: str, chunks: list[Chunk]) -> PaperProfile | None:
    """Build a cited PaperProfile from the paper's chunks; None if the LLM output is unusable.

    Also returns None (after logging) on LLMUnavailable / LLMBadOutput, or if problem/approach
    cite an id that was not given.
    """
    selected = select_chunks(chunks)
    if not selected:
        log.warning("profiles: no chunks paper=%s", paper_id)
        return None
    sources = [SourceItem(id=c.id, text=c.text[:MAX_CHUNK_CHARS], suspicious=c.suspicious) for c in selected]
    valid = {s.id for s in sources}
    system, user = prompt_builder.build_messages(
        PROFILE_TASK.replace("{paper_id}", paper_id),
        f"Build the profile of paper {paper_id}.",
        sources,
    )
    try:
        draft = llm.complete_json(system, user, ProfileDraft, max_tokens=2500)
    except (LLMUnavailable, LLMBadOutput) as exc:
        log.warning("profiles: llm failed paper=%s type=%s", paper_id, type(exc).__name__)
        return None

    if draft.problem.src not in valid or draft.approach.src not in valid:
        log.warning("profiles: invalid problem/approach src paper=%s", paper_id)
        return None
    results = [r for r in draft.results if r.src in valid]
    limitations = [lim for lim in draft.limitations if lim.src in valid]
    claims = [c for c in draft.key_claims if c.src in valid]
    dropped = (len(draft.results) - len(results)) + (len(draft.limitations) - len(limitations)) + (
        len(draft.key_claims) - len(claims)
    )
    if dropped:
        log.info("profiles: dropped %d items with invalid src paper=%s", dropped, paper_id)
    return PaperProfile(
        paper_id=paper_id,
        problem=draft.problem,
        approach=draft.approach,
        architecture_figures=_clean_figs(paper_id, draft.architecture_figures),
        datasets=[d.strip() for d in draft.datasets if d.strip()][:30],
        results=results,
        limitations=limitations,
        key_claims=claims,
    )

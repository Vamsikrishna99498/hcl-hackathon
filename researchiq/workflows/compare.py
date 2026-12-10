"""W2 Compare (modes: named_papers, by_benchmark). Owner: P3.

Resolve 2+ papers, gather profile fields + per-paper search hits (+ W3 diagram reading
for the architecture dimension), then ONE LLM call producing a comparison table, cited
key differences and comparability caveats. Fewer than 2 papers → hand back to W1.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from pydantic import BaseModel

from researchiq.errors import LLMBadOutput, LLMUnavailable
from researchiq.query import llm, prompt_builder
from researchiq.schemas import (
    AnswerDraft,
    BenchmarkRow,
    Claim,
    Conflict,
    FigureCard,
    PaperProfile,
    Route,
    SourceItem,
)
from researchiq.stores import figure_store, index, profile_store
from researchiq.workflows import ask, visual

log = logging.getLogger("researchiq.compare")

DEFAULT_DIMENSIONS = ["objective", "method", "architecture", "datasets", "metrics", "results", "limitations"]
DIMENSION_WORDS = {
    "objective": r"objective|goal|problem|motivation|aim",
    "method": r"method|approach|technique|algorithm|how (do|does)",
    "architecture": r"architecture|diagram|pipeline|component|design|framework|structure",
    "datasets": r"dataset|data set|benchmark|corpus|corpora",
    "metrics": r"metric|measure|evaluat",
    "results": r"result|performance|accuracy|score|outperform|better|best|number",
    "limitations": r"limitation|weakness|shortcoming|drawback|fail",
}
MAX_SOURCES = 24
MAX_SEARCH_DIMS = 3
SEARCH_K = 3
MAX_ARCH_PAPERS = 4
NOT_ENOUGH_NOTE = "Fewer than two papers could be identified for this comparison."

TASK = """Compare the papers in the question using only the sources.
"table": one row per dimension listed below; each row is an object with key "dimension" and one key per paper id (exactly the ids given) whose value is a short cell, or "not reported" if the sources do not say.
"claims": the key differences and similarities. kind "paper_finding" = directly stated in a source and MUST cite its ids; "model_interpretation" = your reading across sources (cite what it rests on); "ai_suggestion" = your own idea.
"caveats": comparability problems for results: different dataset/split, different metric, different model size, reported vs reproduced numbers, different baselines. Each caveat cites the sources it rests on.
"conflicts": cases where the sources disagree on the same benchmark/metric or topic, citing both sides.
"answer": a short summary of the comparison. "evidence_status": "sufficient", "partial" or "insufficient". "missing_info": what the sources do not contain, or null."""


class Caveat(BaseModel):
    text: str
    citations: list[str] = []


class CompareOutput(BaseModel):
    """What the LLM returns for W2."""

    answer: str
    table: list[dict[str, str | int | float | None]] = []
    claims: list[Claim] = []
    caveats: list[Caveat] = []
    conflicts: list[Conflict] = []
    evidence_status: Literal["sufficient", "partial", "insufficient"]
    missing_info: str | None = None


def norm_benchmark(name: str) -> str:
    """'Natural Questions (NQ)' / 'natural-questions' → 'naturalquestionsnq' / 'naturalquestions'."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _benchmark_group(route: Route) -> tuple[str | None, list[BenchmarkRow]]:
    """Pick the benchmark shared by the most papers (filtered by route.benchmark / route.papers)."""
    groups: dict[str, list[BenchmarkRow]] = {}
    names: dict[str, str] = {}
    for row in profile_store.benchmark_table():
        if route.papers and row.paper_id not in route.papers:
            continue
        key = norm_benchmark(row.result.benchmark)
        if not key:
            continue
        groups.setdefault(key, []).append(row)
        names.setdefault(key, row.result.benchmark)
    if route.benchmark:
        want = norm_benchmark(route.benchmark)
        groups = {k: v for k, v in groups.items() if k == want or (want and (want in k or k in want))}
    best_key, best_rows, best_n = None, [], 1
    for key, rows in groups.items():
        n = len({r.paper_id for r in rows})
        if n > best_n:
            best_key, best_rows, best_n = key, rows, n
    return (names[best_key] if best_key else None), best_rows


def _dimensions(question: str) -> tuple[list[str], list[str]]:
    """(dimensions for the table, dimensions explicitly mentioned in the question)."""
    mentioned = [d for d, pat in DIMENSION_WORDS.items() if re.search(pat, question, re.IGNORECASE)]
    return (mentioned or list(DEFAULT_DIMENSIONS)), mentioned


def _profile_sources(profile: PaperProfile) -> list[SourceItem]:
    pid = profile.paper_id
    items = [
        SourceItem(id=profile.problem.src, text=f"[{pid} objective/problem] {profile.problem.text}"),
        SourceItem(id=profile.approach.src, text=f"[{pid} approach] {profile.approach.text}"),
    ]
    for res in profile.results[:3]:
        setting = f" ({res.setting})" if res.setting else ""
        items.append(SourceItem(id=res.src, text=f"[{pid} result] {res.benchmark}, {res.metric} = {res.value}{setting}"))
    for lim in profile.limitations[:2]:
        kind = "stated" if lim.explicit else "inferred"
        items.append(SourceItem(id=lim.src, text=f"[{pid} limitation, {kind}] {lim.text}"))
    if profile.datasets:
        # Dataset names have no src of their own; attach them to the approach source.
        items[1] = SourceItem(id=items[1].id, text=f"{items[1].text}\n[{pid} datasets] {', '.join(profile.datasets)}")
    return items


def _architecture_card(pid: str, profile: PaperProfile | None) -> FigureCard | None:
    if profile and profile.architecture_figures:
        ref = profile.architecture_figures[0]
        for card in figure_store.list_figures(pid):
            if ref in (card.id, card.label):
                return card
    diagrams = figure_store.list_figures(pid, "diagram")
    return diagrams[0] if diagrams else None


def _add(sources: dict[str, SourceItem], item: SourceItem) -> None:
    """Add a source; merge text when two fields share the same src id."""
    if not item.id:
        return
    old = sources.get(item.id)
    if old is None:
        sources[item.id] = item
    elif item.text not in old.text:
        sources[item.id] = SourceItem(id=item.id, text=f"{old.text}\n{item.text}", suspicious=old.suspicious or item.suspicious)


def run(question: str, route: Route) -> AnswerDraft:
    """Compare 2+ papers; hand back to ask.run (once) if fewer than 2 papers are resolved."""
    benchmark_name, bench_rows = None, []
    if route.mode == "by_benchmark":
        benchmark_name, bench_rows = _benchmark_group(route)
        papers = list(dict.fromkeys(r.paper_id for r in bench_rows))
    else:
        papers = list(dict.fromkeys(route.papers))
    if len(papers) < 2:
        return ask.run(question, route, note=NOT_ENOUGH_NOTE)

    dims, mentioned = _dimensions(question)
    if benchmark_name and "results" not in dims:
        dims.append("results")
    per_paper = max(4, MAX_SOURCES // len(papers))
    sources: dict[str, SourceItem] = {}
    arch_sources: dict[str, SourceItem] = {}  # kept outside the cap so diagram readings are never dropped
    evidence_extra: list[str] = []
    figure_images: list[str] = []
    top_score: float | None = None

    for row in bench_rows:
        r = row.result
        setting = f" ({r.setting})" if r.setting else ""
        _add(sources, SourceItem(id=r.src, text=f"[{row.paper_id} result] {r.benchmark}, {r.metric} = {r.value}{setting}"))

    want_arch = "architecture" in dims and (route.mode != "by_benchmark" or "architecture" in mentioned)
    for pid in papers:
        paper_items: list[SourceItem] = []
        profile = profile_store.get_profile(pid)
        if profile is not None:
            paper_items += _profile_sources(profile)
        for dim in (mentioned[:MAX_SEARCH_DIMS] or [""]):
            query = f"{question} {dim}".strip()
            for hit in index.search(query, k=SEARCH_K, paper_ids=[pid]):
                top_score = hit.score if top_score is None else max(top_score, hit.score)
                c = hit.chunk
                paper_items.append(SourceItem(id=c.id, text=c.text, suspicious=c.suspicious))
        for item in paper_items[:per_paper]:
            _add(sources, item)

        if want_arch and papers.index(pid) < MAX_ARCH_PAPERS:
            card = _architecture_card(pid, profile)
            if card is not None:
                sub_route = Route(workflow="visual", mode="diagram", papers=[pid], figure_ref=card.label,
                                  confidence=route.confidence)
                try:
                    sub = visual.run(f"Describe the architecture shown in {card.label} of {pid}.", sub_route)
                except (LLMUnavailable, LLMBadOutput) as exc:
                    log.warning("architecture sub-call failed paper=%s type=%s", pid, type(exc).__name__)
                    sub = None
                if sub is not None and sub.answer:
                    text = f"[{pid} architecture, from {card.label}] {sub.answer}"
                    _add(arch_sources, SourceItem(id=card.id, text=text))
                    evidence_extra += sub.evidence_ids
                    figure_images += sub.figure_images

    items = [s for s in sources.values() if s.id not in arch_sources][:MAX_SOURCES]
    items += list(arch_sources.values())
    if items:
        flagged = {c.id for c in index.get_chunks([s.id for s in items]) if c.suspicious}
        items = [s.model_copy(update={"suspicious": True}) if s.id in flagged else s for s in items]
    evidence_ids = list(dict.fromkeys([s.id for s in items] + evidence_extra))

    if not items:
        return AnswerDraft(
            answer="I could not find evidence in the collection to compare these papers.",
            claims=[],
            evidence_status="insufficient",
            missing_info="No profile fields or passages were found for: " + ", ".join(papers) + ".",
            evidence_ids=[],
        )

    task = f"{TASK}\nPaper ids: {', '.join(papers)}.\nDimensions: {', '.join(dims)}."
    if benchmark_name:
        task += "\nAll listed papers report results on one shared benchmark; focus the comparison on those results."
    system, user = prompt_builder.build_messages(task, question, items)
    out = llm.complete_json(system, user, CompareOutput, max_tokens=2500)

    table = _clean_table(out.table, papers)
    if benchmark_name:
        table.append(_benchmark_row(benchmark_name, bench_rows, papers))
    claims = list(out.claims) + [
        Claim(text=f"Comparability caveat: {c.text}", kind="model_interpretation", citations=c.citations)
        for c in out.caveats
    ]
    return AnswerDraft(
        answer=out.answer.strip(),
        claims=claims,
        evidence_status=out.evidence_status,
        missing_info=out.missing_info,
        conflicts=out.conflicts,
        table=table or None,
        evidence_ids=evidence_ids,
        figure_images=list(dict.fromkeys(figure_images)),
        top_score=top_score,
    )


def _clean_table(rows: list[dict[str, str | int | float | None]], papers: list[str]) -> list[dict]:
    """Keep only 'dimension' + the paper columns (as strings), in a fixed order."""
    out: list[dict] = []
    for row in rows:
        if not row.get("dimension"):
            continue
        cells = {p: "not reported" if row.get(p) in (None, "") else str(row[p]) for p in papers}
        out.append({"dimension": str(row["dimension"]), **cells})
    return out


def _benchmark_row(name: str, rows: list[BenchmarkRow], papers: list[str]) -> dict:
    """Deterministic table row built from the stored benchmark results (with their src ids)."""
    cells: dict[str, list[str]] = {p: [] for p in papers}
    for row in rows:
        r = row.result
        setting = f", {r.setting}" if r.setting else ""
        cells[row.paper_id].append(f"{r.metric} = {r.value}{setting} [{r.src}]")
    return {"dimension": f"{name} (reported)", **{p: "; ".join(v) or "not reported" for p, v in cells.items()}}

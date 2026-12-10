"""W3 Visual (modes: chart, diagram, table). Owner: P3.

Locate one figure/table card, show the model its image (if the file exists) plus the
caption, ingest description and referring paragraphs, and ask a mode-specific question.
Figure not found → hand back to W1 once with a note.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from researchiq.query import llm, prompt_builder
from researchiq.schemas import AnswerDraft, Claim, FigureCard, Route, SourceItem
from researchiq.stores import figure_store, index
from researchiq.workflows import ask

NOT_FOUND_NOTE = "Figure/table not found."
MAX_CONTEXT_CHUNKS = 4
CONCLUSION_SECTIONS = ["result", "discussion", "conclusion"]

TASK_BASE = """Explain the figure or table in the image and the sources to answer the question.
Use the image if one is attached; the source with the figure's id holds its caption, an earlier machine description and paragraphs that refer to it.
If the image is missing or you cannot read a value clearly, set "readable" to false for that part and say so. NEVER guess or invent numbers.
claims: kind "paper_finding" = stated in the sources or plainly visible in the figure, MUST cite the figure id (and chunk ids if used); "model_interpretation" = your reading of trends or meaning; "ai_suggestion" = your own idea.
evidence_status: "sufficient" if the figure answers the question, "partial" if only partly, "insufficient" if not. missing_info: what is missing, or null."""

MODE_TASK = {
    "chart": "Chart: describe the axes and their units, the legend/series, the overall trend, and the key points (peaks, crossovers, best and worst values).",
    "diagram": "Diagram: list the components, the flow between them in order, and the inputs and outputs of the system.",
    "table": "Table: describe the rows and columns, the best values per column, ablation deltas if present, and whether the table supports the authors' stated conclusion.",
}

CONCLUSION_RE = re.compile(r"conclu|support|claim|indicate|result|finding|show|suggest|mean", re.IGNORECASE)
UNREADABLE_PREFIX = "Parts of this figure could not be read reliably, so no values are guessed. "


class VisualOutput(BaseModel):
    """What the LLM returns for W3."""

    answer: str
    claims: list[Claim] = []
    readable: bool = True
    evidence_status: Literal["sufficient", "partial", "insufficient"]
    missing_info: str | None = None


def _norm_label(label: str) -> str:
    """'Fig. 3' / 'figure 3' / 'Table II' → 'figure3' / 'tableii'."""
    s = label.lower().replace("fig.", "figure").replace("tab.", "table")
    s = re.sub(r"\bfig\b", "figure", s)
    s = re.sub(r"\btab\b", "table", s)
    return re.sub(r"[^a-z0-9]", "", s)


def locate_card(question: str, route: Route) -> FigureCard | None:
    """Find the card: metadata lookup if named, else search figure cards (within the paper if known)."""
    paper_id = route.papers[0] if route.papers else None
    ref = route.figure_ref
    if ref and paper_id:
        card = figure_store.get_figure(paper_id, ref)
        if card is not None:
            return card
    if ref:
        # A named figure must match by label; never silently substitute a different figure.
        want = _norm_label(ref)
        for card in figure_store.search_figures(f"{ref} {question}", paper_id, k=5):
            if _norm_label(card.label) == want:
                return card
        return None
    found = figure_store.search_figures(question, paper_id, k=1)
    return found[0] if found else None


def _card_text(card: FigureCard) -> str:
    parts = [f"{card.label} ({card.kind}, page {card.page}). Caption: {card.caption}"]
    if card.description:
        parts.append(f"Description from ingestion: {card.description}")
    if not card.readable:
        parts.append("Note: ingestion marked this figure as hard to read.")
    for para in card.referring_paragraphs[:3]:
        parts.append(f"Referring text: {para}")
    return "\n".join(parts)


def _image(card: FigureCard) -> str | None:
    if card.image_path and Path(card.image_path).is_file():
        return card.image_path
    return None


def run(question: str, route: Route) -> AnswerDraft:
    """Interpret one figure/table; hand back to ask.run (once) if it cannot be found."""
    card = locate_card(question, route)
    if card is None:
        return ask.run(question, route, note=NOT_FOUND_NOTE)

    if route.mode in MODE_TASK:
        mode = route.mode
    else:
        mode = card.kind if card.kind in MODE_TASK else "chart"
    suspicious = any(c.suspicious for c in index.get_chunks([card.id]))
    sources = [SourceItem(id=card.id, text=_card_text(card), suspicious=suspicious)]
    if mode == "table" and CONCLUSION_RE.search(question):
        for chunk in index.get_paper_chunks(card.paper_id, CONCLUSION_SECTIONS)[:MAX_CONTEXT_CHUNKS]:
            if chunk.id != card.id:
                sources.append(SourceItem(id=chunk.id, text=chunk.text, suspicious=chunk.suspicious))

    image = _image(card)
    task = f"{TASK_BASE}\n{MODE_TASK[mode]}"
    if image is None:
        task += "\nNo image is attached: rely only on the text sources and do not state any value they do not contain."
    system, user = prompt_builder.build_messages(task, question, sources)
    out = llm.complete_json(system, user, VisualOutput, images=[image] if image else None, max_tokens=1500)

    answer = out.answer.strip()
    status = out.evidence_status
    if not out.readable or (image is None and not card.readable):
        answer = UNREADABLE_PREFIX + answer
        if status == "sufficient":
            status = "partial"
    return AnswerDraft(
        answer=answer,
        claims=out.claims,
        evidence_status=status,
        missing_info=out.missing_info,
        evidence_ids=[s.id for s in sources],
        figure_images=[image] if image else [],
    )

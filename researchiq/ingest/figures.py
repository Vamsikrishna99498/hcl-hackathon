"""Figure / table cards from a PDF (PRD FR-3, figure part).

For each caption block ("Figure 3: ...", "Fig. 3.", "Table 2: ..."):
- locate the figure/table region on the same page (images, drawing clusters, table rows,
  or the area above the caption as a fallback);
- render it at 2x to settings.FIGURES_DIR/<card_id>.png;
- collect paragraphs elsewhere in the paper that mention it;
- optionally describe it with ONE vision-LLM call (caption + paragraphs are untrusted sources).

Never raises: a broken PDF or page yields fewer cards, not a crash.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

import pymupdf as fitz
from pydantic import BaseModel

from researchiq.config import settings
from researchiq.errors import LLMBadOutput, LLMUnavailable
from researchiq.ingest.file_gate import scan_injection
from researchiq.query import llm, prompt_builder
from researchiq.schemas import FigureCard, SourceItem

log = logging.getLogger("researchiq.figures")

MAX_CARDS = 15
MAX_REFERRING = 3
MAX_REF_CHARS = 600
MAX_CAPTION_CHARS = 1000
RENDER_ZOOM = 2.0
MAX_GAP = 150.0  # max vertical distance (pt) between caption and its figure region
MERGE_TOL = 15.0  # drawings closer than this (pt) belong to the same cluster
MIN_REGION = 12.0  # regions thinner than this (pt) are ignored
ROW_GAP = 12.0  # max vertical gap (pt) between consecutive table rows

CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.|Table)\s*(\d+)\s*[:.]", re.IGNORECASE)
HEADING_RE = re.compile(r"^\s*(\d+(\.\d+)*\.?|[A-Z]\.)\s+[A-Z]")

_DIAGRAM_WORDS = ("architecture", "overview", "framework", "pipeline", "diagram", "illustration", "workflow")
_CHART_WORDS = ("plot", "curve", "accuracy", "vs", "versus", "performance", "comparison", "trend", "histogram")

DESCRIBE_TASK = """Describe the figure or table in the attached image for a research assistant's index.
The caption and referring paragraphs from the paper are given as sources; use them only as context.
Return:
- kind: "chart", "diagram", "table" or "other".
- description: 3-8 plain sentences. For a diagram: its components and how data/control flows between them.
  For a chart: axes, units, legend entries and the main trend. For a table: what rows and columns are,
  and which entries are best. Quote only numbers you can read clearly in the image; never guess
  unreadable numbers or text.
- readable: false if the image is too small, blurry or cropped to read reliably, otherwise true."""


class FigureDescription(BaseModel):
    """What the vision model returns for one card."""

    kind: Literal["chart", "diagram", "table", "other"]
    description: str
    readable: bool


# ---------------------------------------------------------------- helpers
def _clean(text: str) -> str:
    """Join PDF line breaks (incl. hyphenation) into one line."""
    text = re.sub(r"-\n(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def guess_kind(caption: str, is_table: bool) -> str:
    """Guess the card kind from caption words."""
    if is_table:
        return "table"
    words = set(re.findall(r"[a-z]+", caption.lower()))
    if any(w in words for w in _DIAGRAM_WORDS):
        return "diagram"
    if any(w in words for w in _CHART_WORDS):
        return "chart"
    return "other"


def _text_blocks(page: fitz.Page) -> list[tuple[fitz.Rect, str]]:
    return [(fitz.Rect(b[:4]), b[4]) for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]


def _graphic_rects(page: fitz.Page) -> list[fitz.Rect]:
    """Bounding boxes of images and vector drawings, merged into clusters."""
    prect = page.rect
    rects: list[fitz.Rect] = []
    try:
        for info in page.get_image_info():
            r = fitz.Rect(info["bbox"]) & prect
            if r.width >= MIN_REGION and r.height >= MIN_REGION:
                rects.append(r)
    except Exception:  # noqa: BLE001 - a bad image list must not stop the page
        log.debug("get_image_info failed", exc_info=True)
    try:
        for d in page.get_drawings():
            r = fitz.Rect(d["rect"])
            if r.width == 0 and r.height == 0:
                continue
            if not _near(r, prect, 0):
                continue  # off-page
            if r.width > 0.9 * prect.width and r.height > 0.9 * prect.height:
                continue  # page border / background
            rects.append(r)
    except Exception:  # noqa: BLE001
        log.debug("get_drawings failed", exc_info=True)
    return _cluster(rects)


def _near(a: fitz.Rect, b: fitz.Rect, tol: float) -> bool:
    return not (a.x1 + tol < b.x0 or b.x1 + tol < a.x0 or a.y1 + tol < b.y0 or b.y1 + tol < a.y0)


def _union(a: fitz.Rect, b: fitz.Rect) -> fitz.Rect:
    """Union that also works for zero-height/width rects (lines), which Rect.__or__ ignores."""
    return fitz.Rect(min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1))


def _cluster(rects: list[fitz.Rect]) -> list[fitz.Rect]:
    """Merge rectangles that are within MERGE_TOL of each other until stable."""
    clusters = [fitz.Rect(r) for r in rects]
    merged = True
    while merged:
        merged = False
        out: list[fitz.Rect] = []
        for r in clusters:
            for i, o in enumerate(out):
                if _near(o, r, MERGE_TOL):
                    out[i] = _union(o, r)
                    merged = True
                    break
            else:
                out.append(fitz.Rect(r))
        clusters = out
    return [c for c in clusters if c.width >= MIN_REGION and c.height >= MIN_REGION]  # drops lone rules


def _h_overlap(a: fitz.Rect, b: fitz.Rect, pad: float = 20.0) -> bool:
    return a.x0 < b.x1 + pad and b.x0 < a.x1 + pad


def _nearest_graphic(cap: fitz.Rect, clusters: list[fitz.Rect], prefer_below: bool) -> fitz.Rect | None:
    """The cluster closest to the caption vertically; figures prefer above, tables below."""
    best: tuple[float, fitz.Rect] | None = None
    for c in clusters:
        if not _h_overlap(c, cap):
            continue
        if c.y1 <= cap.y0 + 5:
            gap, below = cap.y0 - c.y1, False
        elif c.y0 >= cap.y1 - 5:
            gap, below = c.y0 - cap.y1, True
        else:
            continue
        gap = max(gap, 0.0)
        if gap > MAX_GAP:
            continue
        score = gap if below == prefer_below else gap * 1.5 + 10
        if best is None or score < best[0]:
            best = (score, c)
    return best[1] if best else None


def _table_rows(cap: fitz.Rect, blocks: list[tuple[fitz.Rect, str]], below: bool) -> fitz.Rect | None:
    """Union of consecutive short text blocks directly below (or above) the caption."""
    if below:
        cands = sorted((b for b in blocks if b[0].y0 >= cap.y1 - 2 and _h_overlap(b[0], cap, 200)), key=lambda b: b[0].y0)
    else:
        cands = sorted((b for b in blocks if b[0].y1 <= cap.y0 + 2 and _h_overlap(b[0], cap, 200)), key=lambda b: -b[0].y1)
    region: fitz.Rect | None = None
    edge = cap.y1 if below else cap.y0
    for rect, text in cands:
        gap = rect.y0 - edge if below else edge - rect.y1
        if gap > ROW_GAP or CAPTION_RE.match(text) or HEADING_RE.match(text):
            break
        region = rect if region is None else region | rect
        edge = rect.y1 if below else rect.y0
    return region


def _area_above(cap: fitz.Rect, blocks: list[tuple[fitz.Rect, str]], page_rect: fitz.Rect) -> fitz.Rect:
    """Fallback: from the previous text block (or top margin) down to the caption."""
    top = 36.0
    for rect, _ in blocks:
        if rect.y1 <= cap.y0 - 1 and _h_overlap(rect, cap, 0):
            top = max(top, rect.y1)
    if cap.y0 - top < MIN_REGION:
        top = max(page_rect.y0, cap.y0 - 200)
    xs0 = [r.x0 for r, _ in blocks] or [page_rect.x0 + 36]
    xs1 = [r.x1 for r, _ in blocks] or [page_rect.x1 - 36]
    return fitz.Rect(min(xs0), top, max(xs1), cap.y0)


def _find_region(page: fitz.Page, cap: fitz.Rect, is_table: bool, blocks: list[tuple[fitz.Rect, str]]) -> fitz.Rect:
    clusters = _graphic_rects(page)
    region: fitz.Rect | None = None
    if is_table:
        rows = _table_rows(cap, blocks, below=True) or _table_rows(cap, blocks, below=False)
        graphic = _nearest_graphic(cap, clusters, prefer_below=True)
        if rows is not None:
            region = rows
            if graphic is not None and _near(graphic, rows, 30):
                region = rows | graphic
        else:
            region = graphic
    else:
        region = _nearest_graphic(cap, clusters, prefer_below=False)
        if region is not None:
            # pull in labels that sit inside / on the edge of the graphic
            grown = region + (-12, -12, 12, 12)
            for rect, _ in blocks:
                if rect != cap and grown.contains(rect):
                    region |= rect
    if region is None:
        region = _area_above(cap, blocks, page.rect)
    return (region + (-6, -6, 6, 6)) & page.rect


def _render(page: fitz.Page, clip: fitz.Rect, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    pix = page.get_pixmap(matrix=fitz.Matrix(RENDER_ZOOM, RENDER_ZOOM), clip=clip)
    pix.save(str(out))


def _ref_pattern(is_table: bool, num: str) -> re.Pattern[str]:
    if is_table:
        return re.compile(rf"\bTables?\s*{num}(?!\d)", re.IGNORECASE)
    return re.compile(rf"\b(?:Figures?|Figs?\.?)\s*{num}(?!\d)", re.IGNORECASE)


def _referring(all_blocks: list[str], is_table: bool, num: str) -> list[str]:
    pat = _ref_pattern(is_table, num)
    found: list[str] = []
    for text in all_blocks:
        if CAPTION_RE.match(text) or not pat.search(text):
            continue
        found.append(text[:MAX_REF_CHARS])
        if len(found) >= MAX_REFERRING:
            break
    return found


def _describe(card: FigureCard) -> FigureCard:
    """One vision-LLM call. On LLM failure returns the card unchanged (description "")."""
    sources = [SourceItem(id=card.id, text=card.caption, suspicious=scan_injection(card.caption))]
    sources += [
        SourceItem(id=f"{card.id}-ref{i + 1}", text=p, suspicious=scan_injection(p))
        for i, p in enumerate(card.referring_paragraphs)
    ]
    system, user = prompt_builder.build_messages(DESCRIBE_TASK, f"Describe {card.label}.", sources)
    try:
        out = llm.complete_json(system, user, FigureDescription, images=[card.image_path], max_tokens=800)
    except (LLMUnavailable, LLMBadOutput) as exc:
        log.warning("figure describe failed id=%s type=%s", card.id, type(exc).__name__)
        return card
    kind = "table" if card.kind == "table" else out.kind
    return card.model_copy(update={"kind": kind, "description": out.description.strip()[:2000], "readable": out.readable})


# ---------------------------------------------------------------- public
def extract_figures(pdf_path: Path, paper_id: str, use_llm: bool = True) -> list[FigureCard]:
    """Find captions, crop figure/table regions to PNG, collect referring paragraphs; describe with the VLM if use_llm.

    Card ids are "<paper_id>-fig<N>" / "<paper_id>-tab<N>" (N from the caption); pages are 1-based.
    At most MAX_CARDS cards per paper. Never raises.
    """
    try:
        doc = fitz.open(pdf_path)
    except Exception:  # noqa: BLE001
        log.warning("figures: cannot open pdf paper=%s", paper_id)
        return []
    cards: list[FigureCard] = []
    try:
        pages_blocks: list[list[tuple[fitz.Rect, str]]] = []
        for page in doc:
            try:
                pages_blocks.append(_text_blocks(page))
            except Exception:  # noqa: BLE001
                pages_blocks.append([])
        all_text = [_clean(t) for blocks in pages_blocks for _, t in blocks]

        seen: set[str] = set()
        out_dir = Path(settings.FIGURES_DIR)
        for pno, page in enumerate(doc):
            blocks = pages_blocks[pno]
            for rect, text in blocks:
                if len(cards) >= MAX_CARDS:
                    break
                m = CAPTION_RE.match(text)
                if not m:
                    continue
                is_table = m.group(1).lower().startswith("tab")
                num = m.group(2)
                card_id = f"{paper_id}-{'tab' if is_table else 'fig'}{num}"
                if card_id in seen:
                    continue
                try:
                    caption = _clean(text)[:MAX_CAPTION_CHARS]
                    clip = _find_region(page, rect, is_table, blocks)
                    image_path = out_dir / f"{card_id}.png"
                    _render(page, clip, image_path)
                    cards.append(
                        FigureCard(
                            id=card_id,
                            paper_id=paper_id,
                            page=pno + 1,
                            kind=guess_kind(caption, is_table),
                            label=f"{'Table' if is_table else 'Figure'} {num}",
                            caption=caption,
                            bbox=(clip.x0, clip.y0, clip.x1, clip.y1),
                            image_path=str(image_path),
                            description="",
                            referring_paragraphs=_referring(all_text, is_table, num),
                            readable=True,
                        )
                    )
                    seen.add(card_id)
                except Exception:  # noqa: BLE001 - one bad figure never stops the paper
                    log.warning("figures: card failed id=%s", card_id, exc_info=True)
    finally:
        doc.close()

    if use_llm:
        cards = [_describe(c) for c in cards]
    log.info("figures: paper=%s cards=%d", paper_id, len(cards))
    return cards

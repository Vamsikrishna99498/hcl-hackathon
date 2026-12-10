"""Parse step of ingestion (PRD FR-2). Owner: P2. Internal helpers; not part of CONTRACTS.md.

Reads a PDF with PyMuPDF and returns text blocks with their page, bbox and the
section heading they fall under. Detects section headings (numbered lines or
larger-than-body font), figure/table captions and simple table regions.
Pages without a text layer are recorded as unreadable; one bad page never
stops the paper.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pymupdf as fitz

log = logging.getLogger("researchiq.ingest")

BlockKind = Literal["text", "heading", "caption", "table"]

CAPTION_RE = re.compile(r"^(Figure|Fig\.|Table)\s*\d+[:.]", re.IGNORECASE)
# "3 Results", "3.1 Retrieval evaluator", "4. Experiments", "A Appendix", "A.1 Details"
NUMBERED_HEADING_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}|[A-H](?:\.\d{1,2}){0,2})\.?\s+[A-Z][^\n]{1,80}$")
KNOWN_HEADINGS = {
    "abstract", "introduction", "related work", "background", "method", "methods", "methodology",
    "approach", "experiments", "experimental setup", "results", "evaluation", "discussion",
    "analysis", "limitations", "conclusion", "conclusions", "references", "acknowledgements",
    "acknowledgments", "appendix", "future work",
}
_NUMERIC_TOKEN_RE = re.compile(r"^[\d.,%±+\-–()/]+$")


@dataclass
class Block:
    """One text block of a page, with its location and section."""

    paper_id: str
    page: int  # 1-based
    bbox: tuple[float, float, float, float]
    text: str
    kind: BlockKind = "text"
    section: str | None = None
    font_size: float = 0.0
    bold: bool = False


@dataclass
class ParsedPaper:
    """Result of parsing one PDF."""

    paper_id: str
    n_pages: int
    blocks: list[Block] = field(default_factory=list)
    unreadable_pages: list[int] = field(default_factory=list)  # 1-based
    pdf_title: str | None = None  # from PDF metadata, if any


def _block_from_dict(paper_id: str, page_no: int, b: dict) -> Block | None:
    lines: list[str] = []
    sizes: Counter[float] = Counter()
    bold_chars = 0
    total_chars = 0
    for line in b.get("lines", []):
        spans = line.get("spans", [])
        text = " ".join(s.get("text", "").strip() for s in spans if s.get("text", "").strip())
        if text:
            lines.append(text)
        for s in spans:
            n = len(s.get("text", "").strip())
            if not n:
                continue
            sizes[round(float(s.get("size", 0.0)), 1)] += n
            total_chars += n
            font = str(s.get("font", "")).lower()
            if "bold" in font or int(s.get("flags", 0)) & 16:
                bold_chars += n
    text = "\n".join(lines).strip()
    if not text:
        return None
    size = sizes.most_common(1)[0][0] if sizes else 0.0
    bbox = tuple(float(v) for v in b.get("bbox", (0, 0, 0, 0)))
    return Block(
        paper_id=paper_id,
        page=page_no,
        bbox=bbox,  # type: ignore[arg-type]
        text=text,
        font_size=size,
        bold=total_chars > 0 and bold_chars / total_chars > 0.6,
    )


def _body_font_size(blocks: list[Block]) -> float:
    counts: Counter[float] = Counter()
    for b in blocks:
        counts[b.font_size] += len(b.text)
    return counts.most_common(1)[0][0] if counts else 10.0


def _is_heading(b: Block, body: float) -> bool:
    text = " ".join(b.text.split())
    words = text.split()
    if not words or len(words) > 14 or len(text) > 100 or b.text.count("\n") > 1:
        return False
    if CAPTION_RE.match(text):
        return False
    if text.lower().rstrip(":. ").lstrip("0123456789. ") in KNOWN_HEADINGS and (b.bold or b.font_size > body):
        return True
    if text.endswith((".", ",", ";")) and not NUMBERED_HEADING_RE.match(text):
        return False
    if NUMBERED_HEADING_RE.match(text) and (b.bold or b.font_size >= body) and len(words) <= 12:
        # Avoid numbered list items / table rows: need mostly alphabetic words after the number.
        alpha = sum(1 for w in words[1:] if re.search(r"[A-Za-z]", w))
        return alpha >= max(1, len(words[1:]) // 2)
    if b.font_size >= body + 1.5 and len(words) <= 12:
        return True
    return False


def _is_tableish(b: Block) -> bool:
    """Short multi-column lines, or mostly numeric tokens."""
    tokens = b.text.split()
    if not tokens:
        return False
    numeric = sum(1 for t in tokens if _NUMERIC_TOKEN_RE.match(t))
    lines = b.text.split("\n")
    avg_words = len(tokens) / max(1, len(lines))
    return numeric / len(tokens) >= 0.4 or (avg_words <= 4 and len(tokens) <= 40)


def _group_tables(blocks: list[Block]) -> list[Block]:
    """Merge a 'Table N:' caption and the table-like blocks right after it into one table block.

    Also merges runs of >= 3 consecutive table-like blocks (tables without a detected caption).
    """
    out: list[Block] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        is_table_caption = b.kind == "caption" and b.text.lower().startswith("table")
        if is_table_caption or (b.kind == "text" and _is_tableish(b)):
            j = i + 1
            while (
                j < len(blocks)
                and blocks[j].page == b.page
                and blocks[j].kind == "text"
                and _is_tableish(blocks[j])
            ):
                j += 1
            run = blocks[i:j]
            n_rows = len(run) - (1 if is_table_caption else 0)
            if (is_table_caption and n_rows >= 1) or (not is_table_caption and n_rows >= 3):
                x0 = min(r.bbox[0] for r in run)
                y0 = min(r.bbox[1] for r in run)
                x1 = max(r.bbox[2] for r in run)
                y1 = max(r.bbox[3] for r in run)
                out.append(
                    Block(
                        paper_id=b.paper_id,
                        page=b.page,
                        bbox=(x0, y0, x1, y1),
                        text="\n".join(r.text for r in run),
                        kind="table",
                        section=b.section,
                        font_size=b.font_size,
                    )
                )
                i = j
                continue
        out.append(b)
        i += 1
    return out


def _merge_headings(blocks: list[Block]) -> list[Block]:
    """Join consecutive heading blocks of the same font size (multi-line titles)."""
    out: list[Block] = []
    for b in blocks:
        prev = out[-1] if out else None
        if (
            prev is not None
            and b.kind == "heading"
            and prev.kind == "heading"
            and prev.page == b.page
            and abs(prev.font_size - b.font_size) < 0.5
            and not NUMBERED_HEADING_RE.match(" ".join(b.text.split()))
        ):
            prev.text = f"{prev.text} {b.text}"
            prev.bbox = (
                min(prev.bbox[0], b.bbox[0]),
                min(prev.bbox[1], b.bbox[1]),
                max(prev.bbox[2], b.bbox[2]),
                max(prev.bbox[3], b.bbox[3]),
            )
            continue
        out.append(b)
    return out


def parse_pdf(path: Path, paper_id: str) -> ParsedPaper:
    """Parse a PDF into section-tagged blocks.

    The file must already have passed file_gate.check_pdf. Opening errors propagate
    (the pipeline reports them); errors on single pages are logged and the page is
    marked unreadable.
    """
    doc = fitz.open(Path(path))
    try:
        parsed = ParsedPaper(paper_id=paper_id, n_pages=doc.page_count)
        try:
            meta_title = (doc.metadata or {}).get("title") or ""
            parsed.pdf_title = meta_title.strip() or None
        except Exception:  # metadata is optional
            parsed.pdf_title = None

        raw: list[Block] = []
        for index in range(doc.page_count):
            page_no = index + 1
            try:
                page = doc.load_page(index)
                data = page.get_text("dict", sort=False)
                page_blocks = [
                    blk
                    for b in data.get("blocks", [])
                    if b.get("type", 0) == 0 and (blk := _block_from_dict(paper_id, page_no, b)) is not None
                ]
            except Exception:
                log.warning("paper=%s page=%d could not be read", paper_id, page_no, exc_info=True)
                parsed.unreadable_pages.append(page_no)
                continue
            if not page_blocks:
                # No text layer (scanned page). TODO: OCR fallback if Tesseract is available.
                parsed.unreadable_pages.append(page_no)
                continue
            raw.extend(page_blocks)
    finally:
        doc.close()

    body = _body_font_size(raw)
    for b in raw:
        flat = " ".join(b.text.split())
        if CAPTION_RE.match(flat):
            b.kind = "caption"
        elif _is_heading(b, body):
            b.kind = "heading"
    blocks = _merge_headings(raw)

    section: str | None = None
    for b in blocks:
        if b.kind == "heading":
            section = " ".join(b.text.split())
        b.section = section
    parsed.blocks = _group_tables(blocks)
    return parsed

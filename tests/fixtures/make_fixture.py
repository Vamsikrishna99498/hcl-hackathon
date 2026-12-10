"""Generate tests/fixtures/tiny_paper.pdf: a 2-page fake paper used by ingestion tests.

Run: uv run python tests/fixtures/make_fixture.py
"""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

OUT = Path(__file__).with_name("tiny_paper.pdf")

TITLE = "TinyRAG: A Small Test Paper on Retrieval-Augmented Generation"

INTRO = (
    "Retrieval-augmented generation (RAG) combines a retriever with a language model. "
    "Large models hallucinate facts when the answer is not in their parameters. "
    "In this paper we describe TinyRAG, a minimal pipeline used only for testing ingestion."
)
METHOD = (
    "TinyRAG first splits documents into passages and embeds them with a dense encoder. "
    "At query time the top passages are retrieved with hybrid BM25 and vector search, "
    "then passed to the generator together with the question. "
    "Figure 1 shows the system overview with the retriever and the generator."
)
RESULTS = (
    "We evaluate TinyRAG on BenchX, a small question answering benchmark. "
    "Table 1 reports exact match accuracy on BenchX for the baseline and for TinyRAG. "
    "TinyRAG improves BenchX accuracy from 41.2 to 55.7 exact match."
)
LIMITATIONS = (
    "TinyRAG is evaluated on a single benchmark and a single domain. "
    "Results may not transfer to longer documents."
)

LEFT = 72
WIDTH = 451  # A4 width 595 - 2 * 72


def _heading(page: fitz.Page, y: float, text: str) -> float:
    page.insert_text((LEFT, y), text, fontsize=13, fontname="hebo")
    return y + 22


def _para(page: fitz.Page, y: float, text: str, height: float = 70) -> float:
    rect = fitz.Rect(LEFT, y, LEFT + WIDTH, y + height)
    page.insert_textbox(rect, text, fontsize=10, fontname="helv")
    return y + height + 10


def build(out: Path = OUT) -> Path:
    """Write the fixture PDF and return its path."""
    doc = fitz.open()

    # Page 1: title, introduction, method, figure
    p1 = doc.new_page(width=595, height=842)
    p1.insert_textbox(fitz.Rect(LEFT, 60, LEFT + WIDTH, 110), TITLE, fontsize=16, fontname="hebo", align=1)
    y = 140
    y = _heading(p1, y, "1 Introduction")
    y = _para(p1, y, INTRO)
    y = _heading(p1, y, "2 Method")
    y = _para(p1, y, METHOD)

    # Simple drawn diagram: two boxes and an arrow
    top = y + 10
    retr = fitz.Rect(LEFT + 40, top, LEFT + 180, top + 60)
    gen = fitz.Rect(LEFT + 270, top, LEFT + 410, top + 60)
    for box, label in ((retr, "Retriever"), (gen, "Generator")):
        p1.draw_rect(box, color=(0, 0, 0), fill=(0.85, 0.9, 1.0), width=1)
        p1.insert_textbox(box + (0, 22, 0, 0), label, fontsize=11, fontname="helv", align=1)
    p1.draw_line(fitz.Point(retr.x1, retr.y0 + 30), fitz.Point(gen.x0, gen.y0 + 30), width=1.5)
    p1.insert_text((LEFT, top + 85), "Figure 1: System overview", fontsize=10, fontname="helv")

    # Page 2: results with table, limitations
    p2 = doc.new_page(width=595, height=842)
    y = 72
    y = _heading(p2, y, "3 Results")
    y = _para(p2, y, RESULTS)
    p2.insert_text((LEFT, y), "Table 1: Results on BenchX", fontsize=10, fontname="helv")
    y += 18
    rows = [("Method", "BenchX EM"), ("Baseline", "41.2"), ("TinyRAG", "55.7")]
    for i, (a, b) in enumerate(rows):
        font = "hebo" if i == 0 else "helv"
        p2.insert_text((LEFT + 10, y), a, fontsize=10, fontname=font)
        p2.insert_text((LEFT + 200, y), b, fontsize=10, fontname=font)
        y += 16
    y += 20
    y = _heading(p2, y, "4 Limitations")
    _para(p2, y, LIMITATIONS, height=50)

    doc.set_metadata({"title": TITLE, "author": "ResearchIQ test fixture"})
    doc.save(out, garbage=4, deflate=True)
    doc.close()
    return out


if __name__ == "__main__":
    print(f"wrote {build()}")

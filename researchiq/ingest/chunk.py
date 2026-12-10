"""Chunk step of ingestion (PRD FR-3, text part). Owner: P2. Internal helpers; not part of CONTRACTS.md.

Section-based chunks of roughly 500-800 tokens (approximated as ~0.75 words per token),
with a small word overlap inside a section. Table blocks are never split. Chunk ids are
``P{n}-p{page}-c{i}`` where page is the page the chunk starts on and i is a running
index within that page.
"""

from __future__ import annotations

from collections import defaultdict

from researchiq.ingest.file_gate import scan_injection
from researchiq.ingest.parse import Block, ParsedPaper
from researchiq.schemas import Chunk

MAX_WORDS = 550  # ~730 tokens
MIN_WORDS_BEFORE_PAGE_BREAK = 200  # flush at a page change once the chunk is this big
OVERLAP_WORDS = 40


def embed_text(text: str, title: str | None, section: str | None) -> str:
    """Text used for embedding / BM25: context prefix + raw chunk text."""
    return f"[Paper: {title or 'Unknown'} | Section: {section or 'Unknown'}]\n{text}"


def chunk_paper(parsed: ParsedPaper) -> list[Chunk]:
    """Turn parsed blocks into text Chunks (raw text in Chunk.text, suspicious flag set)."""
    chunks: list[Chunk] = []
    per_page: dict[int, int] = defaultdict(int)

    cur_parts: list[str] = []
    cur_words = 0
    cur_page: int | None = None
    cur_section: str | None = None
    has_new_content = False  # False if cur_parts holds only overlap carried from the last chunk

    def flush(carry_overlap: bool) -> None:
        nonlocal cur_parts, cur_words, cur_page, has_new_content
        text = "\n".join(cur_parts).strip()
        if text and has_new_content and cur_page is not None:
            i = per_page[cur_page]
            per_page[cur_page] += 1
            chunks.append(
                Chunk(
                    id=f"{parsed.paper_id}-p{cur_page}-c{i}",
                    paper_id=parsed.paper_id,
                    page=cur_page,
                    section=cur_section,
                    type="text",
                    text=text,
                    suspicious=scan_injection(text),
                )
            )
        if carry_overlap and text and has_new_content:
            tail = text.split()[-OVERLAP_WORDS:]
            cur_parts = [" ".join(tail)]
            cur_words = len(tail)
        else:
            cur_parts, cur_words = [], 0
        cur_page = None
        has_new_content = False

    for block in parsed.blocks:
        if block.kind == "heading":
            continue  # the heading is carried as Chunk.section
        if block.section != cur_section:
            flush(carry_overlap=False)
            cur_section = block.section
        if cur_page is not None and block.page != cur_page and cur_words >= MIN_WORDS_BEFORE_PAGE_BREAK:
            flush(carry_overlap=True)

        pieces = [block.text] if block.kind == "table" else _split_long(block)
        for piece in pieces:
            n = len(piece.split())
            if has_new_content and cur_words + n > MAX_WORDS:
                flush(carry_overlap=block.kind != "table")
            if not has_new_content:
                cur_page = block.page
            cur_parts.append(piece)
            cur_words += n
            has_new_content = True
    flush(carry_overlap=False)
    return chunks


def _split_long(block: Block) -> list[str]:
    """Split an over-long text block into pieces of at most MAX_WORDS words."""
    words = block.text.split()
    if len(words) <= MAX_WORDS:
        return [block.text]
    return [" ".join(words[i : i + MAX_WORDS]) for i in range(0, len(words), MAX_WORDS)]

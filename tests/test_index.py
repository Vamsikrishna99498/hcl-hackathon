"""Hybrid index: build, search ranking, filters, lookups (uses the local embedding model, no network/LLM)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

import researchiq.stores.index as index
from researchiq.ingest.chunk import chunk_paper
from researchiq.ingest.parse import parse_pdf
from researchiq.schemas import Chunk, FigureCard

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_paper.pdf"


@pytest.fixture
def idx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(index, "settings", dataclasses.replace(index.settings, INDEX_DIR=tmp_path / "index"))
    return index


@pytest.fixture
def built(idx):  # type: ignore[no-untyped-def]
    chunks = chunk_paper(parse_pdf(FIXTURE, "P1"))
    other = Chunk(
        id="P2-p1-c0",
        paper_id="P2",
        page=1,
        section="1 Introduction",
        text="Graph neural networks for molecule property prediction on BenchX-free datasets.",
    )
    card = FigureCard(
        id="P1-tab1",
        paper_id="P1",
        page=2,
        kind="table",
        label="Table 1",
        caption="Table 1: Results on BenchX",
        bbox=(72, 200, 400, 260),
        image_path="data/figures/P1_tab1.png",
        description="Exact match of Baseline (41.2) and TinyRAG (55.7).",
        referring_paragraphs=["Table 1 reports exact match accuracy on BenchX."],
    )
    idx.build_index(chunks + [other], [card], titles={"P1": "TinyRAG", "P2": "GraphPaper"})
    return idx


def test_empty_index_returns_nothing(idx) -> None:  # type: ignore[no-untyped-def]
    assert idx.search("BenchX results") == []
    assert idx.get_chunks(["P1-p1-c0"]) == []
    assert idx.get_paper_chunks("P1") == []


def test_results_chunk_ranks_first(built) -> None:  # type: ignore[no-untyped-def]
    hits = built.search("BenchX results", k=5, types=["text"])
    assert hits[0].chunk.section == "3 Results"
    assert hits[0].chunk.id.startswith("P1-p2-")
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_filters(built) -> None:  # type: ignore[no-untyped-def]
    assert {h.chunk.paper_id for h in built.search("BenchX", paper_ids=["P2"])} == {"P2"}
    tables = built.search("results table", types=["table"])
    assert [h.chunk.id for h in tables] == ["P1-tab1"]
    assert tables[0].chunk.section == "Table 1"
    assert built.search("BenchX", paper_ids=["P7"]) == []


def test_get_chunks_preserves_order(built) -> None:  # type: ignore[no-untyped-def]
    ids = [c.id for c in built.get_paper_chunks("P1") if c.type == "text"]
    wanted = [ids[-1], "missing-id", ids[0], "P1-tab1"]
    assert [c.id for c in built.get_chunks(wanted)] == [ids[-1], ids[0], "P1-tab1"]


def test_get_paper_chunks_sections(built) -> None:  # type: ignore[no-untyped-def]
    res = built.get_paper_chunks("P1", sections=["RESULT", "limit"])
    assert {c.section for c in res} == {"3 Results", "4 Limitations"}
    assert all(c.paper_id == "P1" for c in built.get_paper_chunks("P1"))


def test_reindex_replaces_paper(built) -> None:  # type: ignore[no-untyped-def]
    new = Chunk(id="P2-p1-c0", paper_id="P2", page=1, section="Intro", text="Replaced text about protein folding.")
    built.build_index([new], [])
    assert [c.text for c in built.get_paper_chunks("P2")] == [new.text]
    assert built.get_paper_chunks("P1")  # other papers kept
    assert built.search("protein folding", k=1)[0].chunk.id == "P2-p1-c0"

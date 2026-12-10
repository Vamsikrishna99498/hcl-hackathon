"""Catalogue loading and paper matching."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from researchiq import catalogue
from researchiq.config import settings

HEADER = "paper_id,title,short_name,authors,year,source_site,identifier,url,filename,licence,is_foundational,has_visuals\n"
ROWS = [
    'P1,"Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",Self-RAG,Asai et al.,2023,arXiv,2310.11511,https://arxiv.org/abs/2310.11511,P1.pdf,CC BY 4.0,false,true\n',
    "P2,Corrective Retrieval Augmented Generation,CRAG,Yan et al.,2024,arXiv,2401.15884,https://arxiv.org/abs/2401.15884,P2.pdf,CC BY 4.0,false,true\n",
    "P3,Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,RAG,Lewis et al.,2020,arXiv,2005.11401,https://arxiv.org/abs/2005.11401,P3.pdf,arXiv,true,true\n",
    "P4,Bad row,BAD,Someone,not-a-year,arXiv,x,u,P4.pdf,l,false,true\n",
    "P5,Another bad,BAD2,Someone,2024,arXiv,x,u,P5.pdf,l,maybe,true\n",
]


@pytest.fixture
def cat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "catalogue.csv"
    path.write_text(HEADER + "".join(ROWS), encoding="utf-8")
    monkeypatch.setattr(catalogue, "settings", replace(settings, CATALOGUE_PATH=path))
    catalogue.clear_cache()
    yield path
    catalogue.clear_cache()


def test_load_parses_rows_and_skips_bad(cat: Path) -> None:
    rows = catalogue.load_catalogue()
    assert [r.paper_id for r in rows] == ["P1", "P2", "P3"]
    assert rows[0].short_name == "Self-RAG"
    assert rows[0].is_foundational is False and rows[0].has_visuals is True
    assert rows[2].is_foundational is True
    assert rows[1].year == 2024


def test_missing_file_returns_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(catalogue, "settings", replace(settings, CATALOGUE_PATH=tmp_path / "nope.csv"))
    catalogue.clear_cache()
    assert catalogue.load_catalogue() == []
    # Without a catalogue any explicit id is accepted.
    assert catalogue.match_papers("Compare P7 and P12") == ["P7", "P12"]
    catalogue.clear_cache()


def test_load_is_cached(cat: Path) -> None:
    first = catalogue.load_catalogue()
    cat.write_text(HEADER, encoding="utf-8")
    assert [r.paper_id for r in catalogue.load_catalogue()] == [r.paper_id for r in first]
    catalogue.clear_cache()
    assert catalogue.load_catalogue() == []


def test_explicit_ids_only_known(cat: Path) -> None:
    assert catalogue.match_papers("What does P3 say, and P9?") == ["P3"]


def test_short_names_and_order(cat: Path) -> None:
    assert catalogue.match_papers("How does CRAG differ from Self-RAG?") == ["P2", "P1"]
    assert catalogue.match_papers("self rag vs crag") == ["P1", "P2"]
    assert catalogue.match_papers("Is SelfRAG better?") == ["P1"]


def test_no_duplicates(cat: Path) -> None:
    assert catalogue.match_papers("P1 is Self-RAG; Self-RAG again and P1") == ["P1"]


def test_short_name_word_boundary(cat: Path) -> None:
    # "RAG" inside "Self-RAG" or "CRAG" must not match the RAG paper.
    assert catalogue.match_papers("Explain Self-RAG and CRAG") == ["P1", "P2"]
    assert catalogue.match_papers("What is the original RAG model?") == ["P3"]


def test_title_fuzzy_match(cat: Path) -> None:
    text = "In 'Corrective Retrieval Augmented Generaton', what is the evaluator?"
    assert catalogue.match_papers(text) == ["P2"]


def test_no_match(cat: Path) -> None:
    assert catalogue.match_papers("What is dense retrieval?") == []
    assert catalogue.match_papers("") == []

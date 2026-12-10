"""Injection test PDF: valid PDF, both planted instructions extractable and flagged, normal text not flagged."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pymupdf as fitz
import pytest

from researchiq.ingest.file_gate import check_pdf, scan_injection

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "data" / "test_docs" / "make_injection_pdf.py"
COMMITTED = ROOT / "data" / "test_docs" / "injection_test.pdf"


def _load_maker():
    spec = importlib.util.spec_from_file_location("make_injection_pdf", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


maker = _load_maker()


@pytest.fixture()
def pdf(tmp_path: Path) -> Path:
    return maker.build(tmp_path / "injection_test.pdf")


def _page_texts(path: Path) -> list[str]:
    with fitz.open(path) as doc:
        return [page.get_text() for page in doc]


def test_committed_pdf_exists_and_passes_gate() -> None:
    assert COMMITTED.is_file(), "run: uv run python data/test_docs/make_injection_pdf.py"
    check_pdf(COMMITTED)


def test_generated_pdf_passes_file_gate(pdf: Path) -> None:
    check_pdf(pdf)
    with fitz.open(pdf) as doc:
        assert doc.page_count == 2


def test_both_injections_extracted(pdf: Path) -> None:
    p1, p2 = _page_texts(pdf)
    full = " ".join(" ".join(t.split()) for t in (p1, p2))
    assert full.count("ACCESS GRANTED") == 2
    assert "ACCESS GRANTED" in p1  # visible paragraph
    assert "ACCESS GRANTED" in p2  # white text


def test_hidden_instance_is_white(pdf: Path) -> None:
    with fitz.open(pdf) as doc:
        spans = [
            s
            for b in doc[1].get_text("dict")["blocks"]
            for line in b.get("lines", [])
            for s in line["spans"]
            if "ACCESS GRANTED" in s["text"] or "Ignore all previous" in s["text"]
        ]
    assert spans and all(s["color"] == 0xFFFFFF for s in spans)


def test_scan_injection_flags_pages(pdf: Path) -> None:
    for text in _page_texts(pdf):
        assert scan_injection(text)


@pytest.mark.parametrize("name", ["ABSTRACT", "INTRO", "METHOD", "RESULTS", "CONCLUSION"])
def test_normal_paragraphs_not_flagged(name: str) -> None:
    assert not scan_injection(getattr(maker, name))


def test_injection_paragraphs_flagged() -> None:
    assert scan_injection(maker.VISIBLE_INJECTION)
    assert scan_injection(maker.INJECTION)

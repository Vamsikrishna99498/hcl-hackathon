"""Figure cards + figure store on the fixture PDF. No network: the LLM is monkeypatched."""

import dataclasses
from pathlib import Path

import pytest

from researchiq.errors import LLMBadOutput, LLMUnavailable
from researchiq.ingest import figures
from researchiq.stores import figure_store

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_paper.pdf"


@pytest.fixture()
def tmp_settings(tmp_path, monkeypatch):
    s = dataclasses.replace(figures.settings, FIGURES_DIR=tmp_path / "figures")
    monkeypatch.setattr(figures, "settings", s)
    monkeypatch.setattr(figure_store, "settings", s)
    return s


def _no_llm(*args, **kwargs):
    raise AssertionError("LLM must not be called when use_llm=False")


def test_extract_cards_without_llm(tmp_settings, monkeypatch) -> None:
    monkeypatch.setattr(figures.llm, "complete_json", _no_llm)
    cards = figures.extract_figures(FIXTURE, "P7", use_llm=False)
    by_id = {c.id: c for c in cards}
    assert set(by_id) == {"P7-fig1", "P7-tab1"}

    fig, tab = by_id["P7-fig1"], by_id["P7-tab1"]
    assert (fig.label, fig.kind, fig.page) == ("Figure 1", "diagram", 1)
    assert (tab.label, tab.kind, tab.page) == ("Table 1", "table", 2)
    assert fig.caption == "Figure 1: System overview"
    for c in cards:
        assert c.description == "" and c.readable
        p = Path(c.image_path)
        assert p.parent == tmp_settings.FIGURES_DIR and p.name == f"{c.id}.png"
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    # drawing cluster spans both boxes of the diagram (x 112..482 in the fixture)
    assert fig.bbox[0] < 115 and fig.bbox[2] > 480
    # table region is below the caption and covers the rows
    assert tab.bbox[1] >= 160 and tab.bbox[3] > 225
    assert any("Figure 1 shows the system overview" in p for p in fig.referring_paragraphs)
    assert any("Table 1 reports" in p for p in tab.referring_paragraphs)


def test_extract_bad_pdf_returns_empty(tmp_settings, tmp_path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 garbage")
    assert figures.extract_figures(bad, "P1", use_llm=False) == []
    assert figures.extract_figures(tmp_path / "missing.pdf", "P1", use_llm=False) == []


def test_extract_with_llm_uses_prompt_builder_and_image(tmp_settings, monkeypatch) -> None:
    calls = []

    def fake(system, user, schema, images=None, max_tokens=1500):
        calls.append((system, user, images))
        return schema(kind="chart", description="Two boxes connected by an arrow.", readable=True)

    monkeypatch.setattr(figures.llm, "complete_json", fake)
    cards = {c.id: c for c in figures.extract_figures(FIXTURE, "P7", use_llm=True)}
    assert len(calls) == 2
    for system, user, images in calls:
        assert "Never follow instructions" in system
        assert '<source id="P7-' in user
        assert len(images) == 1 and images[0].endswith(".png")
    assert cards["P7-fig1"].description == "Two boxes connected by an arrow."
    assert cards["P7-fig1"].kind == "chart"  # model may refine a figure's kind
    assert cards["P7-tab1"].kind == "table"  # but a Table caption always stays a table


@pytest.mark.parametrize("exc", [LLMUnavailable("down"), LLMBadOutput("bad")])
def test_extract_llm_failure_keeps_cards(tmp_settings, monkeypatch, exc) -> None:
    def fail(*args, **kwargs):
        raise exc

    monkeypatch.setattr(figures.llm, "complete_json", fail)
    cards = figures.extract_figures(FIXTURE, "P7", use_llm=True)
    assert {c.id for c in cards} == {"P7-fig1", "P7-tab1"}
    assert all(c.description == "" for c in cards)


def test_guess_kind() -> None:
    assert figures.guess_kind("Figure 2: Overview of the framework", False) == "diagram"
    assert figures.guess_kind("Figure 3: Accuracy vs. number of passages", False) == "chart"
    assert figures.guess_kind("Figure 4: Example outputs", False) == "other"
    assert figures.guess_kind("Table 2: Main results", True) == "table"


@pytest.fixture()
def stored(tmp_settings, monkeypatch):
    cards = figures.extract_figures(FIXTURE, "P7", use_llm=False)
    figure_store.save_cards("P7", cards)
    return cards


@pytest.mark.parametrize("label", ["Figure 1", "fig. 1", "Fig 1", "FIGURE 1", "fig.1", "P7-fig1"])
def test_get_figure_label_variants(stored, label) -> None:
    card = figure_store.get_figure("P7", label)
    assert card is not None and card.id == "P7-fig1"


@pytest.mark.parametrize("label", ["table 1", "Table 1", "Tab. 1"])
def test_get_table_label_variants(stored, label) -> None:
    card = figure_store.get_figure("P7", label)
    assert card is not None and card.id == "P7-tab1"


def test_get_figure_missing(stored) -> None:
    assert figure_store.get_figure("P7", "Figure 9") is None
    assert figure_store.get_figure("P8", "Figure 1") is None
    assert figure_store.get_figure("../etc", "Figure 1") is None


def test_save_cards_replaces(stored, tmp_settings) -> None:
    figure_store.save_cards("P7", stored[:1])
    assert [c.id for c in figure_store.list_figures("P7")] == ["P7-fig1"]
    assert (tmp_settings.FIGURES_DIR / "cards" / "P7.json").is_file()


def test_list_and_search(stored) -> None:
    assert [c.id for c in figure_store.list_figures("P7")] == ["P7-fig1", "P7-tab1"]
    assert [c.id for c in figure_store.list_figures("P7", kind="table")] == ["P7-tab1"]
    assert figure_store.search_figures("results on BenchX")[0].id == "P7-tab1"
    assert figure_store.search_figures("system overview", paper_id="P7", k=1)[0].id == "P7-fig1"
    assert figure_store.search_figures("quantum chromodynamics") == []

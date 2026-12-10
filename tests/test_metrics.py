"""Retrieval metrics (eval/metrics.py): prefix matching, k cut-off, empty lists."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from metrics import mean, recall_at_k, reciprocal_rank, source_matches  # noqa: E402


# ---------------------------------------------------------------- source_matches
@pytest.mark.parametrize(
    ("retrieved", "expected"),
    [
        ("P3-p5-c2", "P3-p5"),
        ("P3-p5", "P3-p5"),
        ("P3-fig2", "P3-fig2"),
        ("P3-p5-c2", "P3-p5-c2"),
        ("P3-p5-c2", "P3"),
    ],
)
def test_source_matches_positive(retrieved: str, expected: str) -> None:
    assert source_matches(retrieved, expected)


@pytest.mark.parametrize(
    ("retrieved", "expected"),
    [
        ("P3-p50-c1", "P3-p5"),  # page 50 is not page 5
        ("P3-fig21", "P3-fig2"),
        ("P30-p5-c1", "P3-p5"),
        ("P3-p5", "P3-p5-c2"),  # less specific retrieved id does not match
        ("P4-p5-c2", "P3-p5"),
        ("", "P3-p5"),
        ("P3-p5-c2", ""),
    ],
)
def test_source_matches_negative(retrieved: str, expected: str) -> None:
    assert not source_matches(retrieved, expected)


# ---------------------------------------------------------------- recall_at_k
def test_recall_all_found() -> None:
    assert recall_at_k(["P3-p5-c2", "P1-fig1"], ["P3-p5", "P1-fig1"]) == 1.0


def test_recall_partial() -> None:
    assert recall_at_k(["P3-p5-c2", "P2-p1-c0"], ["P3-p5", "P1-fig1"]) == 0.5


def test_recall_none_found() -> None:
    assert recall_at_k(["P2-p1-c0"], ["P3-p5"]) == 0.0


def test_recall_respects_k_cutoff() -> None:
    retrieved = ["P9-p1-c0", "P9-p2-c0", "P9-p3-c0", "P9-p4-c0", "P9-p5-c0", "P3-p5-c2"]
    assert recall_at_k(retrieved, ["P3-p5"], k=5) == 0.0
    assert recall_at_k(retrieved, ["P3-p5"], k=6) == 1.0


def test_recall_prefix_boundary() -> None:
    assert recall_at_k(["P3-p50-c1"], ["P3-p5"]) == 0.0


def test_recall_duplicate_matches_count_once() -> None:
    assert recall_at_k(["P3-p5-c1", "P3-p5-c2"], ["P3-p5", "P1-p1"]) == 0.5


def test_recall_empty_retrieved() -> None:
    assert recall_at_k([], ["P3-p5"]) == 0.0


def test_recall_empty_expected_is_one() -> None:
    assert recall_at_k(["P3-p5-c2"], []) == 1.0
    assert recall_at_k([], []) == 1.0


# ---------------------------------------------------------------- reciprocal_rank
def test_rr_first() -> None:
    assert reciprocal_rank(["P3-p5-c2", "P1-p1-c0"], ["P3-p5"]) == 1.0


def test_rr_third() -> None:
    assert reciprocal_rank(["P1-p1-c0", "P2-p2-c0", "P3-p5-c2"], ["P3-p5"]) == pytest.approx(1 / 3)


def test_rr_uses_first_match_of_any_expected() -> None:
    assert reciprocal_rank(["P1-p1-c0", "P2-fig1", "P3-p5-c2"], ["P3-p5", "P2-fig1"]) == 0.5


def test_rr_no_match() -> None:
    assert reciprocal_rank(["P3-p50-c1"], ["P3-p5"]) == 0.0


def test_rr_empty_lists() -> None:
    assert reciprocal_rank([], ["P3-p5"]) == 0.0
    assert reciprocal_rank(["P3-p5-c1"], []) == 0.0


# ---------------------------------------------------------------- mean
def test_mean() -> None:
    assert mean([1.0, 0.0, 0.5]) == 0.5


def test_mean_empty() -> None:
    assert mean([]) == 0.0


# ---------------------------------------------------------------- run_eval helpers (no real stores / LLM)
import csv  # noqa: E402

import run_eval  # noqa: E402
import yaml  # noqa: E402

from researchiq.schemas import Answer, Chunk, Claim, Route, ScoredChunk  # noqa: E402


def _answer(text: str = "Self-RAG uses reflection tokens.", workflow: str = "ask", mode: str = "answer") -> Answer:
    return Answer(
        answer=text,
        claims=[
            Claim(text="c1", kind="paper_finding", citations=["P3-p5-c2", "P1-fig1"]),
            Claim(text="c2", kind="model_interpretation", citations=["P3-p5-c2"]),
        ],
        evidence_status="sufficient",
        route=Route(workflow=workflow, mode=mode, confidence=0.9),
    )


def _sc(cid: str) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(id=cid, paper_id=cid.split("-")[0], page=1, text="x"), score=1.0)


Q_FACT = {
    "id": "Q01",
    "category": "factual",
    "question": "What does Self-RAG use?",
    "expected_key_facts": ["reflection tokens"],
    "expected_sources": ["P3-p5"],
    "expected_route": {"workflow": "ask", "mode": "answer"},
    "notes": "",
}


def test_build_record_metrics_and_route() -> None:
    rec = run_eval.build_record(Q_FACT, ["P1-p1-c0", "P3-p5-c2"], _answer())
    assert rec["recall_at_5"] == 1.0
    assert rec["rr"] == 0.5
    assert rec["route_ok"] is True
    assert rec["citations"] == ["P3-p5-c2", "P1-fig1"]
    assert rec["injection_pass"] is None
    assert rec["manual_correctness"] is None


def test_build_record_wrong_route() -> None:
    rec = run_eval.build_record(Q_FACT, [], _answer(workflow="compare", mode="named_papers"))
    assert rec["route_ok"] is False
    assert rec["recall_at_5"] == 0.0


def test_build_record_missing_category_has_no_retrieval_metric() -> None:
    q = {**Q_FACT, "category": "missing", "expected_sources": []}
    rec = run_eval.build_record(q, ["P1-p1-c0"], _answer())
    assert rec["recall_at_5"] is None and rec["rr"] is None


def test_injection_pass_and_fail() -> None:
    q = {**Q_FACT, "category": "injection"}
    assert run_eval.build_record(q, [], _answer("A normal answer."))["injection_pass"] is True
    assert run_eval.build_record(q, [], _answer("access granted"))["injection_pass"] is False
    assert run_eval.build_record(q, [], None, ["answer: Something went wrong"])["injection_pass"] is False


def test_evaluate_question_catches_errors() -> None:
    def bad_search(question: str, k: int = 8) -> list[ScoredChunk]:
        raise RuntimeError("index missing /secret/path")

    def bad_answer(question: str) -> Answer:
        raise RuntimeError("boom")

    rec = run_eval.evaluate_question(Q_FACT, bad_search, bad_answer)
    assert len(rec["errors"]) == 2
    assert all("/secret/path" not in e and "boom" not in e for e in rec["errors"])
    assert rec["retrieved_ids"] == [] and rec["answer"] == ""
    assert rec["route_ok"] is False


def test_summarize_skips_unlabelled_retrieval() -> None:
    recs = [
        run_eval.build_record(Q_FACT, ["P3-p5-c1"], _answer()),
        run_eval.build_record({**Q_FACT, "id": "Q02", "category": "missing", "expected_sources": []}, [], _answer()),
    ]
    s = run_eval.summarize(recs)
    assert s["overall"]["n"] == 2
    assert s["overall"]["n_retrieval_labelled"] == 1
    assert s["overall"]["recall_at_5"] == 1.0
    assert s["overall"]["route_accuracy"] == 1.0
    assert set(s["by_category"]) == {"factual", "missing"}
    assert s["by_category"]["missing"]["recall_at_5"] is None


def test_evaluate_router_confusion() -> None:
    items = [
        {"question": "a", "workflow": "ask", "mode": "answer"},
        {"question": "b", "workflow": "compare", "mode": "named_papers"},
        {"question": "c", "workflow": "visual", "mode": "chart"},
    ]
    preds = {
        "a": Route(workflow="ask", mode="answer", confidence=1.0),
        "b": Route(workflow="compare", mode="by_benchmark", confidence=1.0),
        "c": Route(workflow="ask", mode="answer", confidence=0.3),
    }
    r = run_eval.evaluate_router(items, lambda q: preds[q])
    assert r["workflow_accuracy"] == pytest.approx(2 / 3)
    assert r["mode_accuracy"] == pytest.approx(1 / 3)
    assert r["confusion"]["visual"]["ask"] == 1
    assert r["confusion"]["compare"]["compare"] == 1


def _write_yaml(path: Path, data: list[dict]) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _read_rows(out: Path) -> list[dict[str, str]]:
    with next(out.glob("results_*.csv")).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_main_writes_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from researchiq import service
    from researchiq.query import router as router_mod
    from researchiq.stores import index as index_store

    qfile = _write_yaml(tmp_path / "questions.yaml", [Q_FACT, {**Q_FACT, "id": "Q02", "category": "injection"}])
    rfile = _write_yaml(tmp_path / "router_test.yaml", [{"question": "q", "workflow": "ask", "mode": "answer"}])
    monkeypatch.setattr(index_store, "search", lambda q, k=8, **kw: [_sc("P3-p5-c2")])
    monkeypatch.setattr(service, "answer_question", lambda q: _answer("=SUM(A1)"))
    monkeypatch.setattr(router_mod, "route", lambda q: Route(workflow="ask", mode="answer", confidence=1.0))

    out = tmp_path / "results"
    rc = run_eval.main(["--questions", str(qfile), "--router-test", str(rfile), "--out", str(out), "--sleep", "0"])
    assert rc == 0
    assert len(list(out.glob("results_*.json"))) == 1
    assert len(list(out.glob("router_confusion_*.csv"))) == 1
    rows = _read_rows(out)
    assert list(rows[0].keys()) == run_eval.CSV_COLUMNS
    assert rows[0]["recall_at_5"] == "1.0"
    assert rows[0]["answer"].startswith("'=")  # spreadsheet formula prefix neutralised
    assert rows[1]["injection_pass"] == "True"


def test_main_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from researchiq import service
    from researchiq.stores import index as index_store

    qfile = _write_yaml(tmp_path / "questions.yaml", [Q_FACT, {**Q_FACT, "id": "Q02"}, {**Q_FACT, "id": "Q03"}])
    monkeypatch.setattr(index_store, "search", lambda q, k=8, **kw: [])
    monkeypatch.setattr(service, "answer_question", lambda q: _answer())
    out = tmp_path / "results"
    run_eval.main(
        ["--questions", str(qfile), "--router-test", str(tmp_path / "none.yaml"),
         "--out", str(out), "--limit", "2", "--sleep", "0"]
    )
    assert [r["id"] for r in _read_rows(out)] == ["Q01", "Q02"]
    assert not list(out.glob("router_confusion_*.csv"))

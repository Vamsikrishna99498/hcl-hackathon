"""ResearchIQ Streamlit UI: Library, Ask and Evaluation tabs.

Owner: P1. The UI calls only the public contracts in docs/CONTRACTS.md
(service.answer_question, service.ingest, catalogue.load_catalogue, store getters).
While service.answer_question is still a stub, the Ask tab shows schemas.example_answer().

All model-derived text is rendered with st.text (never as markdown/HTML).
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from researchiq import catalogue, schemas, service
from researchiq.errors import safe_error
from researchiq.stores import figure_store
from researchiq.stores import index as chunk_index

PDF_DIR = Path("data/pdfs")
RESULTS_DIR = Path("eval/results")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_QUESTION_CHARS = 1000

WORKFLOW_LABELS = {
    "ask": "Ask",
    "compare": "Compare",
    "visual": "Visual",
}
KIND_BADGES = {
    "paper_finding": ("Paper finding", "green"),
    "model_interpretation": ("Interpretation", "blue"),
    "ai_suggestion": ("AI suggestion", "orange"),
}
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
FIGURE_ID = re.compile(r"^(P\d+)-(fig|tab)\d+$")

EXAMPLE_QUESTIONS = [
    "Compare the architectures of P1 and P2 using their diagrams.",
    "Which papers report results on the same benchmark? Compare them.",
    "Explain the trend in Figure 3 of P1: axes, legend and key points.",
    "What does Table 2 of P2 indicate? Relate it to the authors' conclusions.",
    "Does the collection have enough evidence to say RAG reduces hallucination in long-form QA?",
]



# ---------------------------------------------------------------- helpers
def _safe_message(exc: Exception) -> str:
    """Generic user message + reference id; full detail goes to logs only."""
    return safe_error(exc)


def _as_dict(obj: Any) -> dict:
    """Accept a Pydantic model or a plain dict."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(obj)


def _safe_id(value: str) -> str:
    """Citation ids are shown in labels (markdown); only allow plain id characters."""
    return value if SAFE_ID.match(value or "") else "invalid-id"


def _get_answer(question: str) -> dict:
    """Call the single backend entry point; show the demo answer while it is still a stub."""
    try:
        return _as_dict(service.answer_question(question))
    except NotImplementedError:  # TODO: remove once service.answer_question is implemented
        return {**_as_dict(schemas.example_answer()), "demo": True}
    except Exception as exc:  # service should never raise; belt and braces
        return {"error": _safe_message(exc)}


# ---------------------------------------------------------------- citations
def _render_citation(cid: str) -> None:
    """Expander showing the cited chunk text or figure image."""
    with st.expander(f"Source {_safe_id(cid)}"):
        try:
            fig = FIGURE_ID.match(cid)
            if fig:
                _render_figure(cid, fig.group(1))
            else:
                _render_chunk(cid)
        except Exception as exc:
            st.text(_safe_message(exc))


def _render_chunk(cid: str) -> None:
    chunks = chunk_index.get_chunks([cid])
    if not chunks:
        st.text("Source not found in the index.")
        return
    chunk = chunks[0]
    st.caption(f"Paper {_safe_id(chunk.paper_id)} · page {int(chunk.page)}")
    if chunk.suspicious:
        st.warning("This source contains text that looks like instructions to the model. It was treated as untrusted.")
    st.text(chunk.text)


def _render_figure(cid: str, paper_id: str) -> None:
    card = next((c for c in figure_store.list_figures(paper_id) if c.id == cid), None)
    if card is None:
        st.text("Figure not found.")
        return
    st.caption(f"Paper {_safe_id(card.paper_id)} · page {int(card.page)}")
    if card.image_path and Path(card.image_path).is_file():
        st.image(card.image_path)
    st.text(card.caption)


# ---------------------------------------------------------------- answer view
def _render_answer(ans: dict) -> None:
    if "error" in ans:
        st.error(ans["error"])
        return

    route = ans.get("route") or {}
    wf = WORKFLOW_LABELS.get(route.get("workflow", ""), "Ask")
    mode = str(route.get("mode", "")).replace("_", " ")
    mode = mode if re.fullmatch(r"[a-z ]{1,30}", mode) else ""
    st.caption(f"Routed to: {wf} · {mode} (confidence {float(route.get('confidence', 0)):.2f})")

    status = ans.get("evidence_status", "insufficient")
    if status == "sufficient":
        st.success("Evidence: sufficient")
    elif status == "partial":
        st.warning("Evidence: partial")
    else:
        st.error("Evidence: insufficient")
    if ans.get("missing_info"):
        st.markdown("**Missing information**")
        st.text(ans["missing_info"])

    st.markdown("#### Answer")
    st.text(ans.get("answer", ""))

    table = ans.get("table")
    if table:
        st.markdown("#### Comparison")
        st.dataframe(pd.DataFrame(table).astype(str), hide_index=True, width="stretch")

    claims = ans.get("claims") or []
    if claims:
        st.markdown("#### Claims")
    for claim in claims:
        label, color = KIND_BADGES.get(claim.get("kind"), ("Interpretation", "blue"))
        with st.container(border=True):
            st.markdown(f":{color}-background[{label}]")
            st.text(claim.get("text", ""))
            for cid in claim.get("citations") or []:
                _render_citation(cid)

    conflicts = ans.get("conflicts") or []
    if conflicts:
        st.markdown("#### Conflicts")
    for conflict in conflicts:
        with st.container(border=True):
            st.text(f"{conflict.get('topic', '')}: {conflict.get('note', '')}")
            for cid in conflict.get("sources") or []:
                _render_citation(cid)


# ---------------------------------------------------------------- tabs
def library_tab() -> None:
    st.subheader("Paper library")
    try:
        rows = [_as_dict(p) for p in catalogue.load_catalogue()]
        st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True, width="stretch")
    except NotImplementedError:  # TODO: remove once catalogue is implemented
        st.info("Catalogue not available yet.")
    except Exception as exc:
        st.error(_safe_message(exc))

    st.subheader("Add papers")
    files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    use_llm = st.checkbox("Describe figures and build paper profiles (uses the LLM)", value=True)
    if files and st.button("Process uploads"):
        paths, rejected = [], []
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.size > MAX_UPLOAD_BYTES:
                rejected.append(f.name)
                continue
            # Never trust the uploaded filename; the file gate does the real validation.
            path = PDF_DIR / f"upload_{uuid.uuid4().hex[:8]}.pdf"
            path.write_bytes(f.getvalue())
            paths.append(path)
        for name in rejected:
            st.error("A file was rejected: larger than 50 MB.")
        if not paths:
            return
        with st.spinner("Processing papers..."):
            try:
                report = _as_dict(service.ingest(paths, use_llm=use_llm))
            except NotImplementedError:  # TODO: remove once ingestion is implemented
                st.info("Ingestion backend not available yet.")
                return
            except Exception as exc:
                st.error(_safe_message(exc))
                return
        st.success(
            f"Ingested {len(report['ok'])} paper(s): {report['n_chunks']} chunks, {report['n_figures']} figures."
        )
        for _filename, reason in report.get("failed", []):
            st.error("A file could not be processed:")
            st.text(reason)


def ask_tab() -> None:
    st.caption("Examples")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, q in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(q[:40] + "…", help=q, width="stretch"):
            st.session_state["question"] = q

    with st.form("ask"):
        question = st.text_area("Your question", key="question", max_chars=MAX_QUESTION_CHARS)
        submitted = st.form_submit_button("Ask")
    if submitted:
        if not question.strip():
            st.error("Please enter a question.")
        else:
            with st.spinner("Searching the papers..."):
                st.session_state["answer"] = _get_answer(question.strip())
    if st.session_state.get("answer", {}).get("demo"):
        st.info("Backend not connected yet: showing a demo answer.")
    if "answer" in st.session_state:
        _render_answer(st.session_state["answer"])


def evaluation_tab() -> None:
    st.subheader("Evaluation results")
    csvs = sorted(RESULTS_DIR.glob("*.csv"), key=lambda p: p.stat().st_mtime) if RESULTS_DIR.is_dir() else []
    if not csvs:
        st.info("No results yet. Run `uv run python eval/run_eval.py`.")
        return
    latest = csvs[-1]
    st.caption(f"Latest run: {latest.name}")
    try:
        df = pd.read_csv(latest)
    except Exception as exc:
        st.error(_safe_message(exc))
        return
    # TODO: column names are a guess; align with the CSV P1's eval/run_eval.py writes.
    metric_cols = [c for c in ("recall_at_5", "rr", "route_correct") if c in df.columns]
    if metric_cols:
        cols = st.columns(len(metric_cols))
        names = {"recall_at_5": "Recall@5", "rr": "MRR", "route_correct": "Route accuracy"}
        for col, name in zip(cols, metric_cols):
            col.metric(names[name], f"{pd.to_numeric(df[name], errors='coerce').mean():.2f}")
    st.dataframe(df.astype(str), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="ResearchIQ", layout="wide")
    st.title("ResearchIQ")
    st.caption("Cited answers, comparisons and figure explanations over a research paper collection.")
    library, ask, evaluation = st.tabs(["Library", "Ask", "Evaluation"])
    with library:
        library_tab()
    with ask:
        ask_tab()
    with evaluation:
        evaluation_tab()


main()

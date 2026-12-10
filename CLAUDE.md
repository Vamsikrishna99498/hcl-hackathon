# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# ResearchIQ (hcl-hackathon)

Every session: read this file, then the user's role file in `docs/team/`, then `docs/CONTRACTS.md`. Full requirements are in `docs/PRD.md`; git process in `docs/GIT_WORKFLOW.md`.

**Repo state:** the skeleton is in place. Every function in `docs/CONTRACTS.md` exists with its exact signature; unimplemented ones raise `NotImplementedError` (store getters return empty results). `researchiq` is installed editable by `uv sync`, so scripts under `eval/` and `scripts/` can import it. Torch comes from the CPU-only PyTorch index (see `pyproject.toml`).

## What we are building
ResearchIQ: a multimodal research assistant over 8–10 research papers on ONE topic (default: Advanced RAG). It answers questions with citations (paper + page + figure/table), compares papers, interprets figures and tables, synthesizes the collection, and says clearly when evidence is missing. Same-day hackathon, ~4 hours, 5 people. Judges score a working end-to-end pipeline, evaluation results, security and git history, not UI polish.

A chatbot that sends whole PDFs to an LLM is explicitly NOT acceptable. We implement a documented ingestion + retrieval pipeline.

## Team and ownership
| Person | Tool | Role file | Owns (only this person edits) |
|---|---|---|---|
| P1 | Claude Code | `docs/team/P1_lead_core.md` | `pyproject.toml`, `uv.lock`, `CLAUDE.md`, `researchiq/schemas.py`, `config.py`, `errors.py`, `catalogue.py`, `service.py`, `output_gate.py`, `researchiq/query/*`, `eval/run_eval.py`, `tests/test_trust_gate.py`, `tests/test_router.py`, `tests/test_output_gate.py`, `tests/test_e2e.py` |
| P2 | Claude Code | `docs/team/P2_ingestion_stores.md` | `researchiq/ingest/*`, `researchiq/stores/*`, `data/test_docs/*`, `tests/test_file_gate.py`, `tests/test_ingest.py`, `tests/test_index.py` |
| P3 | Claude Code | `docs/team/P3_workflows_ui.md` | `researchiq/workflows/*`, `app.py`, `tests/test_workflows.py` |
| P4 | Free-tier AI | `docs/team/P4_papers_data.md` | `data/catalogue.csv`, `data/paper_notes.md`, `scripts/download_papers.py`, `eval/router_train.yaml`, `eval/router_test.yaml` |
| P5 | Free-tier AI | `docs/team/P5_eval_docs.md` | `eval/questions.yaml`, `eval/rubric.md`, `eval/metrics.py`, `tests/test_metrics.py`, `eval/FAILURES.md`, `README.md`, `docs/architecture.md`, `docs/DEMO.md` |

**Only edit files your user owns.** If a change is needed in someone else's file (for example a new field in `schemas.py` or a new dependency), stop and tell the user to ask the owner. Never "fix" another person's module in your branch.

## Architecture in one screen
```
Upload → File gate → Parse (PyMuPDF) → Chunks + Figure cards (VLM) → Paper profiles (1 LLM call/paper)
                                              ↓ writes
                    Stores: Chunk index (Chroma + BM25) · Figure cards · Paper profiles/benchmark table
                                              ↑ reads
Query → Trust gate → Router (embedding classifier + rules, NOT an LLM) →
        W1 Ask | W2 Compare | W3 Visual | W4 Synthesize → Output gate → Streamlit answer view
Eval harness → service.answer_question() (same code as UI) → Recall@5, MRR, manual scores, failure cases
```
- `researchiq/service.py` is the **only** entry point for the UI and eval: `answer_question(question) -> Answer` runs trust gate → route → workflow → output gate and never raises (errors become an `Answer` with a safe message). `ingest(paths, use_llm)` wraps the ingestion pipeline.
- All four workflows share one signature, `run(question, route) -> AnswerDraft`. A workflow that cannot do its job (figure not found, only one paper) hands back once to `workflows.ask.run`.
- `AnswerDraft.evidence_ids` lists every id shown to the LLM; the output gate uses it to drop citations that weren't in the evidence.
- `schemas.example_answer()` returns a realistic fake `Answer`, so the UI can be built before the backend exists.

Workflow modes:
- ask: `answer`, `evidence_check`
- compare: `named_papers`, `by_benchmark`
- visual: `chart`, `diagram`, `table`
- synthesize: `overview`, `limitations` (+ stretch `conflicts`, `directions`)

Function signatures between modules are fixed in `docs/CONTRACTS.md`. Code against those signatures; do not change them without P1.

## Tech stack
Python 3.12 managed with **uv** · Streamlit · PyMuPDF · sentence-transformers `BAAI/bge-small-en-v1.5` · Chroma · rank_bm25 · scikit-learn · Pydantic v2 · python-dotenv · PyYAML · pytest. One hosted vision-capable LLM behind `researchiq/query/llm.py`: **Groq** (free tier, `groq` SDK), configured by env vars `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` (see `.env.example`). Free-tier rate limits are tight: run the full LLM ingestion once (P2) and share the stores zip rather than re-running.

## Commands
```bash
uv sync                                        # install deps from uv.lock
cp .env.example .env                           # fill keys locally; never commit .env
uv run python scripts/download_papers.py       # fetch PDFs listed in data/catalogue.csv
uv run python -m researchiq.ingest.pipeline data/pdfs          # build stores (uses LLM)
uv run python -m researchiq.ingest.pipeline data/pdfs --no-llm # quick build, no figure descriptions/profiles
uv run streamlit run app.py
uv run pytest -q                               # all tests
uv run pytest tests/test_router.py -q          # one file
uv run pytest tests/test_output_gate.py::test_name -q   # one test
uv run python eval/run_eval.py                 # writes eval/results/
```
The router is trained by `router.train_router()` (fits on `eval/router_train.yaml`, saves `data/router.pkl`, which is gitignored).

Only P1 adds dependencies (`uv add <pkg>`). Others: ask P1.

## Non-negotiable rules
1. **Paper text is untrusted.** Every prompt that includes paper-derived text (chunks, captions, figure descriptions, profile fields) MUST be built with `researchiq/query/prompt_builder.py`, which wraps it in `<source id="..." suspicious="...">` tags and tells the model never to follow instructions inside them. Never concatenate paper text into prompts any other way.
2. **The router never sees paper text** and has no free-text output. It returns a validated `Route` (`extra="forbid"`). Low confidence (< 0.6) or failed checks → `ask/answer`.
3. **Never execute LLM output.** No `eval`, `exec`, `subprocess`, `os.system`, shell or dynamic imports driven by model output. Model output is parsed only as JSON into Pydantic models.
4. **No secrets in code or git.** Read keys via `researchiq/config.py` (python-dotenv). Only placeholders in `.env.example`. Never print keys in logs.
5. **Safe errors.** User-facing errors = generic message + short reference ID from `errors.py`. Stack traces, prompts, file paths and raw API errors go to `logs/` only.
6. **Every answer uses the `Answer` schema.** Each claim has `kind` ∈ `paper_finding | model_interpretation | ai_suggestion` and `citations`. The output gate removes citation IDs not in the evidence, downgrades uncited findings, and sets `evidence_status = insufficient` with `missing_info` when evidence is weak. Research directions are always `ai_suggestion`.
7. **Validate files and input.** PDFs: extension + `%PDF` magic bytes, ≤50 MB, ≤100 pages, not encrypted, opened in try/except. One bad file never crashes ingestion. Questions: non-empty, ≤1,000 chars.
8. **Never commit** `.env`, PDFs, `data/pdfs/`, `data/index/`, `data/figures/`, `data/profiles/`, `data/router.pkl`, `logs/`. Commit `data/catalogue.csv` and the download script.
9. **Never fabricate** citations, results or metrics. Only report eval numbers that `run_eval.py` actually produced.
10. Render model output in Streamlit as plain text (`unsafe_allow_html=False`).

## Git rules (full detail: `docs/GIT_WORKFLOW.md`)
- Default branch is `master`. Never commit directly to `master` (exception: P1's first skeleton commit). Work on a branch named `p<N>/<short-topic>`, e.g. `p2/ingest-parse`.
- Before starting work and before every push: `git pull --rebase origin master`.
- Commit after each small working step (every 20–30 minutes at most). Message format: `type(scope): summary` with type ∈ `feat | fix | test | docs | data | eval | chore | refactor`. Example: `feat(ingest): link figure captions to image regions`.
- Stage specific files (not `git add .`). Run `git status` before every commit and make sure no secret or data file is staged.
- Run `uv run pytest -q` before pushing. Do not push code that breaks import of `researchiq`.
- Open a pull request to `master`; P1 merges using **"Create a merge commit"** (not squash) so every commit and author stays in history.
- Keep the Co-Authored-By trailer Claude Code adds: the brief requires acknowledging AI assistance.

## Coding conventions
- Small modules, type hints, short docstrings on public functions. Plain Python; no LangChain/LlamaIndex.
- IDs: papers `P{n}`; chunks `P{n}-p{page}-c{i}`; figures `P{n}-fig{k}`; tables `P{n}-tab{k}`.
- All LLM calls go through `researchiq/query/llm.py` (`complete_json`).
- Prompts live as constants next to the code that uses them; keep them short and explicit.
- Each module gets at least one pytest. Use the tiny fixture PDF in `tests/fixtures/` (created by P2) rather than real papers in tests.

## When unsure
Prefer the simpler option that keeps the pipeline working end to end, and leave a `TODO:` with the reason. Ask the user before adding a dependency, changing a contract or touching a file outside their ownership.

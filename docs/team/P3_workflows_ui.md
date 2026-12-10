# P3: Workflows + Streamlit UI (Claude Code)

**You build what answers the questions and what the judges see:** the four workflows (W1 Ask, W2 Compare, W3 Visual, W4 Synthesize) and the Streamlit app.

**You own:** `researchiq/workflows/*`, `app.py`, `tests/test_workflows.py`.

## Start of every Claude Code session
Say: *"I am P3. Read CLAUDE.md, docs/team/P3_workflows_ui.md and docs/CONTRACTS.md."*

Rules for every workflow (see CONTRACTS.md): evidence only via store functions · prompts only via `prompt_builder.build_messages` · LLM only via `llm.complete_json` with a Pydantic schema · every id shown to the LLM listed in `evidence_ids` · return `AnswerDraft`.

---

## Task 1: UI skeleton on a fake answer (0:10–0:45) → branch `p3/ui-skeleton`
> Build app.py in Streamlit with three tabs per PRD §6.4: Library (catalogue table from catalogue.load_catalogue(), file uploader that calls service.ingest and shows IngestReport ok/failed), Ask (text box → service.answer_question; until the backend exists use schemas.example_answer()), Evaluation (reads the newest CSV in eval/results/ if present, else "No results yet"). Ask view shows: route label ("Routed to: Compare · by benchmark"), the answer, evidence status (coloured), missing info, each claim with a badge (Paper finding / Interpretation / AI suggestion) and its citations as expanders that show the chunk text (stores.index.get_chunks) or the figure image, a conflicts section, and the comparison table when present. Render all model text as plain text (no unsafe_allow_html). Errors show only the safe message.

Commits: `feat(ui): app layout with library, ask and evaluation tabs`, `feat(ui): answer view with claim badges and citations`.

## Task 2: W1 Ask (0:45–1:30) → branch `p3/w1-ask`
Code against the stubs; switch to real `search()` when P2 merges (~1:15).
> Implement workflows/ask.py per PRD FR-7 W1, modes answer and evidence_check: search(question, k=8, paper_ids=route.papers or None) → SourceItems → one complete_json call that (1) splits the question into sub-questions, (2) marks each covered/partly/not covered with chunk ids, (3) answers only covered parts as claims with citations, (4) states specifically what is missing. In evidence_check mode the sufficiency verdict is the main answer. Set evidence_ids and top_score. Test with monkeypatched search and llm in tests/test_workflows.py.

**1:30 checkpoint with P1:** a real question in the UI returns a cited answer.

## Task 3: W3 Visual (1:30–2:00) → branch `p3/w3-visual`
Needs P2's figure cards (~1:50; use `list_figures` stubs until then).
> Implement workflows/visual.py per PRD FR-7 W3, modes chart/diagram/table: locate the figure (figure_store.get_figure if route.figure_ref, else search_figures(question, paper_id)); gather image path, caption, ingest description and referring paragraphs as SourceItems; for table questions about conclusions also search that paper's results/discussion/conclusion chunks; call complete_json with images=[image_path] and a mode-specific instruction (chart: axes, units, legend, trend, key points; diagram: components, flow, inputs/outputs; table: rows/columns, best values, ablation deltas, whether it supports the authors' conclusion); if unreadable, say so and never guess numbers. Put the image in figure_images. Figure not found → hand back to ask.run once with a note.

## Task 4: W2 Compare (2:00–2:30) → branch `p3/w2-compare`
> Implement workflows/compare.py per PRD FR-7 W2, modes named_papers and by_benchmark: resolve papers (route.papers, or benchmark_table() grouped by benchmark with ≥2 papers, filtered by route.benchmark if given); dimensions from the question or the defaults; for each paper × dimension gather profile fields + search(question+dimension, paper_ids=[p], k=3); architecture dimension → call visual.run on each paper's first architecture figure and include the result; one complete_json call producing the comparison table (rows=dimensions, columns=papers), key differences as cited claims, and comparability caveats (dataset/split, metric, model size, reported vs reproduced, baselines). Fewer than 2 papers → hand back to ask.

## Task 5: W4 Synthesize (2:30–2:50) → branch `p3/w4-synthesize`
> Implement workflows/synthesize.py per PRD FR-7 W4 with modes overview and limitations (conflicts and directions only if time allows): use profile_store.all_profiles(); overview = problem+approach per paper → themes and contrasts; limitations = only explicit ones, clustered, with paper counts. Every claim cites profile src ids; include those ids in evidence_ids. directions (stretch): each direction = evidence claims (paper_finding) + one ai_suggestion claim.

## Task 6: Polish (2:50–3:00) → branch `p3/ui-polish`
- Eval tab shows Recall@5, MRR, route accuracy and the per-question table.
- Show the "suspicious source" warning when a cited chunk has `suspicious=True`.
- Spinner while answering; example question buttons for the demo.

## After 3:00: fixes only
Fix bugs from the eval. Take 3–4 screenshots for P5's README: answer with citations, comparison table, figure answer, injection flag.

## Done means
- [ ] All four workflows return valid `AnswerDraft`s with real evidence ids
- [ ] W2 can call W3 for architecture diagrams
- [ ] UI shows route, badges, citations (text and images), evidence status, conflicts
- [ ] No raw errors or HTML rendering of model output
- [ ] Workflow tests pass with mocked search/LLM

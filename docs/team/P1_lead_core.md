# P1: Lead + core pipeline (Claude Code)

**You are the integrator.** You build the skeleton everyone codes against, the core query path (trust gate → router → output gate → `service.py`), the eval runner, and you merge all PRs.

**You own:** `pyproject.toml`, `uv.lock`, `CLAUDE.md`, `.env.example`, `.gitignore`, `researchiq/__init__.py`, `schemas.py`, `config.py`, `errors.py`, `catalogue.py`, `service.py`, `output_gate.py`, `researchiq/query/*`, `eval/run_eval.py`, `tests/test_trust_gate.py`, `tests/test_router.py`, `tests/test_output_gate.py`, `tests/test_e2e.py`.

## Start of every Claude Code session
Say: *"I am P1. Read CLAUDE.md, docs/team/P1_lead_core.md and docs/CONTRACTS.md."*

---

## Task 1: Skeleton (0:10–0:30) → commit directly to `master`
This is the only direct commit to `master`. Everyone is waiting for it, so ship stubs fast and fill them in later.

1. Copy the team pack into the repo root: `CLAUDE.md`, `.gitignore`, `.env.example`, `docs/`.
2. Pick the LLM provider (one vision-capable model the team has a key for).
3. Prompt Claude Code:

> Read CLAUDE.md, docs/PRD.md §7 and docs/CONTRACTS.md. Create the project skeleton:
> 1. Remove main.py. Create the package `researchiq/` with every module listed in docs/CONTRACTS.md (core, ingest, stores, query, workflows, output_gate, service, catalogue), plus `app.py`, `eval/`, `scripts/`, `tests/`, `tests/fixtures/`, `data/test_docs/`.
> 2. `researchiq/schemas.py`: all Pydantic models from PRD §7 and CONTRACTS.md, plus `example_answer()` returning a realistic fake Answer with 3 claims of different kinds and one conflict.
> 3. Every other function from CONTRACTS.md as a stub with the exact signature, a one-line docstring, and `raise NotImplementedError` (search/stores stubs may return empty lists).
> 4. `config.py` reading env vars with python-dotenv; `errors.py` with the exception classes and `safe_error()`.
> 5. `tests/test_imports.py` that imports every module.
> Do not implement real logic yet. Show me the file tree when done.

4. Add dependencies (CPU torch is large, so start this early):
```bash
uv add streamlit pymupdf sentence-transformers chromadb rank-bm25 scikit-learn pydantic python-dotenv pyyaml rapidfuzz
uv add <provider SDK>          # e.g. anthropic, or openai, or google-genai
uv add --dev pytest
uv run pytest -q
```
5. Commit and push:
```bash
git add .
git status        # confirm: no .env
git commit -m "chore: project skeleton with module stubs, schemas and dependencies"
git push origin master
```
6. Post in the team chat: "Skeleton on master: pull now, run `uv sync`."

## Task 2: Trust gate, prompt builder, LLM wrapper (0:30–1:15) → branch `p1/core-query`
> Implement researchiq/query/trust_gate.py, prompt_builder.py and llm.py exactly as in docs/CONTRACTS.md and PRD FR-5 and FR-9.
> - trust_gate.validate_question: strip; reject empty, >1000 chars, obvious jailbreak phrases ("ignore previous instructions", "reveal your system prompt") and clearly off-topic requests, with UserInputError messages safe to show.
> - prompt_builder.build_messages: system prompt with the untrusted-source rule; each SourceItem wrapped as <source id="..." suspicious="true|false">...</source>; escape any "</source" inside the text.
> - llm.complete_json: provider from settings; JSON output validated with the given Pydantic schema; 30s timeout; 2 retries with backoff; one repair retry on invalid JSON; images supported for the vision model; raise LLMUnavailable / LLMBadOutput. Never log the API key.
> - Tests in tests/test_trust_gate.py and a prompt_builder test that checks wrapping and escaping.

Commits (example): `feat(query): add trust gate input validation`, `feat(query): add prompt builder with untrusted source tags`, `feat(query): add LLM JSON wrapper with retries`, `test(query): cover trust gate and prompt builder`. Push, open the PR, ask P2 or P3 to merge.

## Task 3: Output gate + service (1:15–1:30) → branch `p1/service`
> Implement output_gate.finalize per PRD FR-8 and service.answer_question / service.ingest per CONTRACTS.md. finalize: drop citation ids not in draft.evidence_ids; downgrade paper_finding claims with no valid citation to model_interpretation; force ai_suggestion for synthesize/directions claims; if no valid claims remain or draft.top_score is below a threshold in config, set evidence_status="insufficient" and fill missing_info. answer_question: validate_question → route → dispatch to workflows.<x>.run → finalize; catch every exception and return an Answer whose text is safe_error(exc). Until the router exists, route() returns ask/answer. Add tests/test_output_gate.py.

**1:30 checkpoint:** with P2's index and P3's W1 merged, run `uv run streamlit run app.py` and ask one real question. Fix integration issues first, before anything else.

## Task 4: Router (1:30–2:30) → branch `p1/router`
Needs P4's `eval/router_train.yaml` and `router_test.yaml` (due 1:45). Until they arrive, use 5 examples per class that you write yourself.
> Implement query/router.py per PRD FR-6: level 1 = bge-small embeddings + LogisticRegression on eval/router_train.yaml (4 workflow classes), cached to data/router.pkl by train_router(); level 2 = keyword rules for the mode; entity extraction with regex for figure/table refs and catalogue.match_papers for papers; consistency checks; confidence < 0.6 or failed check → ask/answer. Validate into Route (extra="forbid"). tests/test_router.py: accuracy on eval/router_test.yaml printed, plus tests that adversarial questions still return a valid Route.

Commits: `feat(router): embedding classifier for workflow`, `feat(router): keyword rules for modes and entity extraction`, `test(router): held-out accuracy and adversarial cases`.

## Task 5: Eval runner (2:30–3:00) → branch `p1/eval-runner`
Needs P5's `eval/questions.yaml` and `eval/metrics.py`.
> Implement eval/run_eval.py: for each question in eval/questions.yaml, call stores.index.search(question, k=5) for retrieval ids and service.answer_question(question) for the answer; compute recall_at_k and reciprocal_rank with eval/metrics.py against expected_sources; record route correctness against expected_route; write eval/results/results_<timestamp>.json and a results.csv with columns id, category, question, expected_key_facts, expected_sources, retrieved_ids, recall@5, rr, route_ok, answer, evidence_status, citations, manual_correctness, manual_groundedness, manual_citation_accuracy (the last three empty, for P4/P5 to fill). Print the summary: mean Recall@5, MRR, route accuracy, per category. Also run the router on eval/router_test.yaml and save a confusion matrix.

## Task 6: Run the eval (3:00–3:30)
1. `uv run python eval/run_eval.py`
2. Commit: `eval(results): first full evaluation run` (include the CSV and JSON in `eval/results/`).
3. Share the CSV with P4 and P5 for manual scoring. They commit the scored file back.
4. Run `uv run pytest -q`; fix any red tests (yours or ask the owner).

## Task 7: Release (3:50)
```bash
git checkout master && git pull origin master
uv run pytest -q
git tag -a v1.0 -m "Hackathon submission"
git push origin v1.0
```
Check on GitHub that the repo is **public**, the README renders, and no secret or PDF is in the tree. Submit the URL.

## Merging duties (all day)
- Check the team chat for "PR open" every ~15 minutes.
- Use the merge checklist in `docs/GIT_WORKFLOW.md` §5. Always **Create a merge commit**, never squash.
- When someone needs a dependency or schema change: make it on a tiny branch (`p1/add-dep-x`), merge it, post "pull + uv sync".

## Done means
- [ ] `service.answer_question()` works for all four workflows and never shows a stack trace
- [ ] Router accuracy on the held-out set reported, adversarial cases pass
- [ ] Output gate tests pass
- [ ] Eval results committed with real numbers
- [ ] `v1.0` tagged, URL submitted

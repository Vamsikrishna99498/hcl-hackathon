# Team plan: ResearchIQ in 4 hours, 5 people

Read this (5 min), then your own file. Fill in the names now.

| | Name | Tool | Role | Your file |
|---|---|---|---|---|
| P1 | ________ | Claude Code | Lead + core pipeline + merges | `P1_lead_core.md` |
| P2 | ________ | Claude Code | Ingestion + stores | `P2_ingestion_stores.md` |
| P3 | ________ | Claude Code | Workflows + Streamlit UI | `P3_workflows_ui.md` |
| P4 | ________ | Free-tier AI | Papers + data | `P4_papers_data.md` |
| P5 | ________ | Free-tier AI | Evaluation + docs | `P5_eval_docs.md` |

**P1 should be the repo owner (Vamsikrishna99498)** if he has Claude Code, because the lead merges PRs and may need repo settings.

## Why this split
- The three Claude Code users build all the code, split into three areas that only meet through the function signatures in `docs/CONTRACTS.md`. Nobody waits on anyone after the 0:30 skeleton.
- The two free-tier AI users do the work that needs human judgement and reading, not an agent: choosing papers, writing labelled data, evaluation questions with expected sources, manual scoring, and all documentation. These are required deliverables and worth as many points as code.
- Free-tier AIs can't read the repo, so P4 and P5 paste `docs/team/CHAT_CONTEXT.md` into their chat first.

## Who needs what from whom

| Producer | Delivers | To | By |
|---|---|---|---|
| P1 | Skeleton with stubs + schemas on `master` | everyone | 0:30 |
| P4 | Catalogue + PDFs on the Drive folder | P2, P5 | 0:45 |
| P2 | `search()` working on real papers | P3 | 1:15 |
| P1 | `prompt_builder`, `llm.complete_json`, `output_gate` | P3 | 1:15 |
| P4 | `paper_notes.md` (figures, tables, benchmarks per paper) | P5, P3 | 1:45 |
| P4 | `router_train.yaml` + `router_test.yaml` | P1 | 1:45 |
| P2 | Figure cards + profiles + `stores_<time>.zip` on the Drive | P3, P1 | 2:15 |
| P5 | `questions.yaml` (15–20) + `metrics.py` | P1 | 2:30 |
| P1 | `eval/results/` from `run_eval.py` | P4, P5 | 3:10 |
| P4 + P5 | Manual scores + 2 failure cases | P5 → README | 3:30 |

## Timeline

| Time | P1 (CC) | P2 (CC) | P3 (CC) | P4 (AI) | P5 (AI) |
|---|---|---|---|---|---|
| 0:00–0:10 | Kickoff: everyone reads this file + their role file; P1 shares the LLM key privately; P4 creates the shared Drive folder | | | | |
| 0:10–0:30 | Skeleton + stubs + deps → `master` | Fixture PDF; file gate (on own branch, rebase at 0:30) | UI layout on `example_answer()` | Choose topic papers | Rubric, eval template |
| 0:30–1:15 | Trust gate, prompt builder, llm, errors | Parse + chunk + index | UI skeleton PR; start W1 | Catalogue, download PDFs, share | `metrics.py` + tests |
| 1:15–1:30 | Output gate + `service.py` | Index PR; help integration | W1 on real search | Download script | Start questions from catalogue |
| **1:30** | **Checkpoint: a real question answered with citations in the UI** | | | | |
| 1:30–2:30 | Router (classifier + rules); merges | Figure cards, profiles, stores zip | W3, W2, W4 | `paper_notes.md`, router data | Questions with expected sources; architecture doc |
| 2:30–3:00 | `run_eval.py`; merges | Injection PDF; error cases; tests | Eval tab; route label; polish | Pick demo questions, check conflict pair | README draft, `DEMO.md` |
| **3:00** | **Feature freeze: only fixes from now** | | | | |
| 3:00–3:30 | Run eval, commit results | Fix bugs found by eval | Fix bugs found by eval | Manual scoring | Manual scoring, `FAILURES.md` |
| 3:30–3:50 | Final merges, tests green | README setup check | Screenshots | Demo rehearsal | README final + results |
| 3:50–4:00 | Tag `v1.0`, submit URL | Demo rehearsal (everyone) | | | |

## Communication rules
- One team chat. Post: "PR open: <link>", "merged: <what>", "blocked on: <what> from <who>".
- Blocked for more than 10 minutes → say so in the chat immediately.
- Contract change needed → P1 decides within 5 minutes and posts the change.
- **Never paste the API key in a commit, PR, issue or the public repo.** Share it only in a private message. Rotate the key after the event.

## If time runs short (cut in this order)
1. W4 `conflicts` and `directions` modes
2. LLM verifier / hybrid LLM router (stretch anyway)
3. Eval tab polish (results can live in the README instead)
4. W2 `by_benchmark` (keep `named_papers`)

**Never cut:** cited answers (W1), one comparison, one figure question, missing-evidence handling, the injection test, the eval results, and the README.

# Git workflow

Repo: https://github.com/Vamsikrishna99498/hcl-hackathon · default branch: **`master`** · 5 collaborators.

Judges look at the history: many meaningful commits from all five people are good; one huge last-minute commit is explicitly discouraged.

## 1. One-time setup (everyone, first 5 minutes)

```bash
git config --global user.name  "Your Name"
git config --global user.email "the-email-on-your-github-account"
git clone https://github.com/Vamsikrishna99498/hcl-hackathon.git
cd hcl-hackathon
```
Use the email linked to your GitHub account, or your commits won't show on your profile or in the contributors list.

Code people (P1–P3) also run:
```bash
pip install uv            # if uv is not installed (or see https://docs.astral.sh/uv/)
uv sync                   # after P1's skeleton is merged
cp .env.example .env      # paste the LLM key you got privately; NEVER commit .env
```

## 2. Branches

- `master` = always working. Never commit to it directly (only exception: P1's first skeleton commit).
- One branch per task: `p<N>/<short-topic>`

| Person | Example branches |
|---|---|
| P1 | `p1/skeleton`, `p1/trust-gate`, `p1/router`, `p1/output-gate`, `p1/service`, `p1/eval-runner` |
| P2 | `p2/file-gate`, `p2/parse-chunk`, `p2/index`, `p2/figure-cards`, `p2/profiles`, `p2/injection-pdf` |
| P3 | `p3/ui-skeleton`, `p3/w1-ask`, `p3/w2-compare`, `p3/w3-visual`, `p3/w4-synthesize`, `p3/eval-tab` |
| P4 | `p4/catalogue`, `p4/router-data`, `p4/paper-notes` |
| P5 | `p5/eval-questions`, `p5/metrics`, `p5/readme`, `p5/architecture-doc`, `p5/failures` |

Keep branches short-lived: open a PR within about 45 minutes. Small PRs merge without conflicts; big ones don't.

## 3. The loop (repeat for every task)

```bash
git checkout master
git pull origin master                 # get everyone's merged work
git checkout -b p2/parse-chunk         # new branch for this task

# ... work ...
git status                             # check: no .env, no PDFs, no data/index
git add researchiq/ingest/parse.py tests/test_ingest.py    # add specific files, not "git add ."
git commit -m "feat(ingest): extract page text and section headings with PyMuPDF"

# before pushing, catch up with master:
git pull --rebase origin master
uv run pytest -q                       # code people only
git push -u origin p2/parse-chunk
```
Then on GitHub: **Compare & pull request** → base `master` → write 1–3 lines on what it does → **Create pull request** → message P1.

## 4. Commit messages

Format: `type(scope): what changed`, in the present tense, under ~72 characters.

| type | use for |
|---|---|
| `feat` | new functionality |
| `fix` | bug fix |
| `test` | tests only |
| `docs` | README, docs/ |
| `data` | catalogue, paper notes, router data |
| `eval` | eval questions, results, failure analysis |
| `chore` | setup, config, dependencies |
| `refactor` | restructuring without behaviour change |

Good:
- `feat(router): add embedding classifier with 0.6 confidence fallback`
- `fix(parse): skip pages with no text layer instead of crashing`
- `data(catalogue): add 9 papers from arXiv and ACL Anthology`
- `eval(questions): add 3 figure questions with expected sources`
- `docs(readme): add setup and run instructions`

Bad: `update`, `fix`, `changes`, `final`, `asdf`, `final final 2`.

**Commit often:** after every small step that works, at least every 20–30 minutes. Aim for 8–15 commits per person over the 4 hours.

**AI acknowledgement:** Claude Code adds a `Co-Authored-By:` trailer; keep it. P4 and P5 add a trailer line when an AI helped write the content:
```bash
git commit -m "eval(questions): add 15 evaluation questions" -m "Assisted-by: ChatGPT (free tier)"
```

## 5. Pull requests and merging (P1 is the merger)

- P1 reviews every PR quickly (2–3 minutes): CI-free checklist below, then **Merge pull request → "Create a merge commit"**. **Do not use Squash**: it collapses everyone's commits into one and hides the history judges look at.
- P1's own PRs: P1 merges them (plan change: P1 writes all the code).
- After a merge, everyone else runs `git pull --rebase origin master` on their branch.
- Delete the branch on GitHub after merging (button on the PR).

**Merge checklist (P1):**
- [ ] Only files the author owns (see `CLAUDE.md` ownership table)
- [ ] No `.env`, keys, PDFs, `data/index`, `data/figures`, `data/profiles`, `logs/`
- [ ] Tests pass locally after merge (`uv run pytest -q`)
- [ ] Commit messages follow the format

## 6. Avoiding conflicts

- **File ownership** (table in `CLAUDE.md`) is the main protection: two people never edit the same file.
- Shared files have one owner: `pyproject.toml`, `uv.lock`, `schemas.py`, `CLAUDE.md` → P1; `README.md` → P5. Need a change? Message the owner with the exact change.
- **New dependency?** Ask P1. P1 runs `uv add <pkg>`, commits `pyproject.toml` + `uv.lock`, and everyone runs `uv sync` after pulling.

**If you get a conflict during `git pull --rebase`:**
```bash
git status                       # shows conflicted files
# open each file, keep the right lines, delete the <<<<<<< ======= >>>>>>> markers
git add <file>
git rebase --continue
```
Stuck? `git rebase --abort` restores your branch as it was; then ask P1. Never use `git push --force` on `master`. On your own branch after a rebase, use `git push --force-with-lease` only.

## 7. Never commit
`.env`, API keys, PDFs, `data/pdfs/`, `data/index/`, `data/figures/`, `data/profiles/`, `data/router.pkl`, `logs/`, `.venv/`. These are in `.gitignore`. If one was committed by mistake, tell P1 **immediately**. A pushed key must be revoked and replaced at the provider, because deleting it in a later commit does not remove it from the history.

## 8. Timeline of merges

| Time | What lands on `master` |
|---|---|
| 0:30 | P1 skeleton (stubs, schemas, config, `.gitignore`, `.env.example`, deps) |
| 0:45 | P4 catalogue · P3 UI skeleton (on fake answer) · P5 rubric + metrics |
| 1:15 | P2 parse + chunks + index (search works) · P1 trust gate + prompt builder + llm |
| 1:30 | **Checkpoint:** P3 W1 + P1 service + output gate → one real question works in the UI |
| 2:30 | P2 figure cards + profiles · P3 W2, W3, W4 · P1 router · P4 router data · P5 questions |
| 3:00 | **Feature freeze.** P2 injection PDF · P1 eval runner. Only fixes after this |
| 3:30 | P5 README, architecture, failures · eval results committed |
| 3:50 | P1 tags the release: `git tag -a v1.0 -m "Hackathon submission" && git push origin v1.0` |
| 4:00 | Submit the repo URL |

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project state

This is a freshly scaffolded `uv` Python project (`uv init` output) for an HCL hackathon. It contains only a placeholder `main.py` with a `main()` entry point; there is no application code, no dependencies, no tests, and no lint/format configuration yet. The README is empty. Update this file as real architecture is added.

## Environment

- Python 3.12 (pinned in `.python-version`; `pyproject.toml` requires `>=3.12`).
- Package/env manager: `uv` (installed at `~/.local/bin/uv.exe`).
- Platform: Windows, PowerShell 5.1 — use `;` rather than `&&` to chain commands.
- Git for Windows is installed (`C:\Program Files\Git`); remote `origin` is https://github.com/Vamsikrishna99498/hcl-hackathon (shared team repo, default branch `master`).

## Commands

```powershell
uv run main.py          # run the app (creates .venv and syncs on first run)
uv add <package>        # add a runtime dependency (updates pyproject.toml + uv.lock)
uv add --dev <package>  # add a dev dependency (e.g. pytest, ruff)
uv sync                 # install/refresh the environment from the lockfile
```

No test runner or linter is configured. If pytest is added (`uv add --dev pytest`), run tests with `uv run pytest`, and a single test with `uv run pytest path/to/test_file.py::test_name`.

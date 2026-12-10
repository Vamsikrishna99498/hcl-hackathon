"""The ONLY entry point the UI and eval call.

answer_question: trust gate -> router -> workflow -> output gate. It never raises: user input problems
come back as their safe message, anything else as a generic message with a reference id (details go to
logs/ only, CLAUDE.md rule 5).
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path

from researchiq import output_gate
from researchiq.errors import UserInputError, safe_error
from researchiq.query import router, trust_gate
from researchiq.schemas import Answer, IngestReport, Route

log = logging.getLogger("researchiq.service")

# Workflow name -> module. `run` is looked up at call time so tests can monkeypatch it, and heavy store
# dependencies are only imported when a question is actually answered.
WORKFLOW_MODULES = {
    "ask": "researchiq.workflows.ask",
    "compare": "researchiq.workflows.compare",
    "visual": "researchiq.workflows.visual",
}


def _error_answer(message: str) -> Answer:
    return Answer(
        answer=message,
        claims=[],
        evidence_status="insufficient",
        route=Route(workflow="ask", mode="answer", confidence=0.0),
    )


def answer_question(question: str) -> Answer:
    """Trust gate -> route -> workflow -> output gate. Never raises: errors become an Answer with a safe message."""
    try:
        cleaned = trust_gate.validate_question(question)
        route = router.route(cleaned)
        module = importlib.import_module(WORKFLOW_MODULES[route.workflow])
        draft = module.run(cleaned, route)
        return output_gate.finalize(draft, route)
    except UserInputError as exc:
        return _error_answer(str(exc))
    except Exception as exc:  # noqa: BLE001 - global handler: generic message + ref, details to logs/
        return _error_answer(safe_error(exc))


def ingest(paths: list[Path], use_llm: bool = True) -> IngestReport:
    """Ingest PDFs into the stores (wraps ingest.pipeline.ingest_paths)."""
    from researchiq.ingest import pipeline

    return pipeline.ingest_paths([Path(p) for p in paths], use_llm=use_llm)

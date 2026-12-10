"""Every module imports, and the shared contracts hold."""

import importlib

import pytest

MODULES = [
    "researchiq.config",
    "researchiq.schemas",
    "researchiq.errors",
    "researchiq.catalogue",
    "researchiq.service",
    "researchiq.output_gate",
    "researchiq.ingest.file_gate",
    "researchiq.ingest.parse",
    "researchiq.ingest.chunk",
    "researchiq.ingest.figures",
    "researchiq.ingest.profiles",
    "researchiq.ingest.pipeline",
    "researchiq.stores.index",
    "researchiq.stores.figure_store",
    "researchiq.stores.profile_store",
    "researchiq.query.trust_gate",
    "researchiq.query.prompt_builder",
    "researchiq.query.router",
    "researchiq.query.llm",
    "researchiq.workflows.ask",
    "researchiq.workflows.compare",
    "researchiq.workflows.visual",
    "researchiq.workflows.synthesize",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_example_answer_is_valid() -> None:
    from researchiq.schemas import Answer, example_answer

    ans = example_answer()
    assert isinstance(ans, Answer)
    assert {c.kind for c in ans.claims} == {"paper_finding", "model_interpretation", "ai_suggestion"}
    assert ans.conflicts


def test_route_forbids_extra_fields() -> None:
    from pydantic import ValidationError

    from researchiq.schemas import Route

    with pytest.raises(ValidationError):
        Route(workflow="ask", mode="answer", confidence=0.9, note="injected")


def test_safe_error_hides_details() -> None:
    from researchiq.errors import UserInputError, safe_error

    msg = safe_error(RuntimeError("secret path /home/x and key sk-123"))
    assert msg.startswith("Something went wrong (ref: ")
    assert "secret" not in msg
    assert safe_error(UserInputError("Question is empty.")) == "Question is empty."

"""Router: embedding classifier + keyword rules, never an LLM, never sees paper text (PRD FR-6)."""

from __future__ import annotations

from researchiq.schemas import Route


def route(question: str) -> Route:
    """Classify the question into a validated Route; low confidence or failed checks -> ask/answer."""
    raise NotImplementedError


def train_router() -> None:
    """Fit the classifier on eval/router_train.yaml and save it to data/router.pkl."""
    raise NotImplementedError

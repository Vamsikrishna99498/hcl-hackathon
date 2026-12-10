"""All Pydantic models shared across ResearchIQ (PRD §7 + docs/CONTRACTS.md).

Owner: P1. Ask P1 before adding or changing a field.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


# ---------------------------------------------------------------- ingestion
class Chunk(BaseModel):
    id: str  # e.g. "P3-p5-c2"
    paper_id: str
    page: int
    section: str | None = None
    type: Literal["text", "figure", "table"] = "text"
    text: str
    suspicious: bool = False


class FigureCard(BaseModel):
    id: str  # e.g. "P3-fig2" / "P3-tab1"
    paper_id: str
    page: int
    kind: Literal["chart", "diagram", "table", "other"]
    label: str  # "Figure 2"
    caption: str
    bbox: tuple[float, float, float, float]
    image_path: str
    description: str  # from the vision model at ingest
    referring_paragraphs: list[str] = []
    readable: bool = True


class Cited(BaseModel):
    text: str
    src: str


class Result(BaseModel):
    benchmark: str
    metric: str
    value: float | str
    setting: str | None = None
    src: str


class Limitation(BaseModel):
    text: str
    explicit: bool
    src: str


class PaperProfile(BaseModel):
    paper_id: str
    problem: Cited
    approach: Cited
    architecture_figures: list[str] = []
    datasets: list[str] = []
    results: list[Result] = []
    limitations: list[Limitation] = []
    key_claims: list[Cited] = []


class PaperMeta(BaseModel):
    """One row of data/catalogue.csv."""

    paper_id: str
    title: str
    short_name: str
    authors: str
    year: int
    source_site: str
    identifier: str
    url: str
    filename: str
    licence: str
    is_foundational: bool
    has_visuals: bool


class IngestReport(BaseModel):
    ok: list[str]  # paper_ids ingested
    failed: list[tuple[str, str]]  # (filename, safe reason)
    n_chunks: int
    n_figures: int


# ---------------------------------------------------------------- retrieval
class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


class BenchmarkRow(BaseModel):
    paper_id: str
    result: Result


class SourceItem(BaseModel):
    """One piece of evidence going into a prompt."""

    id: str  # chunk / figure / profile-field id
    text: str
    suspicious: bool = False


# ---------------------------------------------------------------- query + answer
class Route(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow: Literal["ask", "compare", "visual", "synthesize"]
    mode: str
    papers: list[str] = []
    figure_ref: str | None = None
    benchmark: str | None = None
    confidence: float


class Claim(BaseModel):
    text: str
    kind: Literal["paper_finding", "model_interpretation", "ai_suggestion"]
    citations: list[str] = []


class Conflict(BaseModel):
    topic: str
    sources: list[str]
    note: str


class AnswerDraft(BaseModel):
    """What a workflow returns, before the output gate."""

    answer: str
    claims: list[Claim]
    evidence_status: Literal["sufficient", "partial", "insufficient"]
    missing_info: str | None = None
    conflicts: list[Conflict] = []
    table: list[dict] | None = None
    evidence_ids: list[str]  # every id actually shown to the LLM
    figure_images: list[str] = []  # image paths to display in the UI
    top_score: float | None = None  # best retrieval score, for the abstain rule


class Answer(BaseModel):
    answer: str
    claims: list[Claim]
    evidence_status: Literal["sufficient", "partial", "insufficient"]
    missing_info: str | None = None
    conflicts: list[Conflict] = []
    table: list[dict] | None = None  # W2 comparison table
    route: Route


def example_answer() -> Answer:
    """A realistic fake Answer so the UI can be built before the backend exists."""
    return Answer(
        answer=(
            "Self-RAG and CRAG both check retrieval quality before generating, but in different places: "
            "Self-RAG trains the generator to decide when to retrieve and to critique its own output, "
            "while CRAG adds a separate retrieval evaluator that can trigger web search."
        ),
        claims=[
            Claim(
                text="Self-RAG trains the generator to emit reflection tokens that decide when to retrieve "
                "and whether a passage is relevant.",
                kind="paper_finding",
                citations=["P1-p3-c2", "P1-fig1"],
            ),
            Claim(
                text="CRAG's evaluator is an external component, so it can be added to an existing RAG "
                "pipeline without retraining the generator.",
                kind="model_interpretation",
                citations=["P2-p4-c1"],
            ),
            Claim(
                text="Combining a lightweight external evaluator with self-reflection could reduce cost "
                "while keeping accuracy; this has not been tested in the collection.",
                kind="ai_suggestion",
                citations=[],
            ),
        ],
        evidence_status="partial",
        missing_info="No paper reports both methods on the same benchmark split with the same base model.",
        conflicts=[
            Conflict(
                topic="PopQA accuracy",
                sources=["P1-tab2", "P2-tab1"],
                note="Reported numbers differ, but the papers use different retrievers and model sizes, "
                "so they are not directly comparable.",
            )
        ],
        table=[
            {"dimension": "objective", "P1": "Adaptive, self-critiquing retrieval", "P2": "Robustness to bad retrieval"},
            {"dimension": "architecture", "P1": "Reflection tokens in the generator", "P2": "Retrieval evaluator + web search"},
            {"dimension": "benchmarks", "P1": "PopQA, PubHealth, ARC", "P2": "PopQA, PubHealth, ARC, Biography"},
        ],
        route=Route(workflow="compare", mode="named_papers", papers=["P1", "P2"], confidence=0.82),
    )

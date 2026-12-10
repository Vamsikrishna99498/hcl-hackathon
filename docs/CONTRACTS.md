# Interface contracts

These signatures let five people build in parallel. P1 commits all of them as **stubs** in the skeleton (T+0:30); each owner then replaces their stubs with real code. **Do not change a signature without asking P1**, because other people's code depends on it.

All data models live in `researchiq/schemas.py` (see `docs/PRD.md` §7). Two models are added there beyond the PRD:

```python
class SourceItem(BaseModel):          # one piece of evidence going into a prompt
    id: str                           # chunk / figure / profile-field id
    text: str
    suspicious: bool = False

class AnswerDraft(BaseModel):         # what a workflow returns, before the output gate
    answer: str
    claims: list[Claim]
    evidence_status: Literal["sufficient", "partial", "insufficient"]
    missing_info: str | None = None
    conflicts: list[Conflict] = []
    table: list[dict] | None = None
    evidence_ids: list[str]           # every id actually shown to the LLM
    figure_images: list[str] = []     # image paths to display in the UI
    top_score: float | None = None    # best retrieval score, for the abstain rule

class IngestReport(BaseModel):
    ok: list[str]                     # paper_ids ingested
    failed: list[tuple[str, str]]     # (filename, safe reason)
    n_chunks: int
    n_figures: int

class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float

class BenchmarkRow(BaseModel):
    paper_id: str
    result: Result

class PaperMeta(BaseModel):           # one row of data/catalogue.csv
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
```

`schemas.example_answer() -> Answer` returns a realistic fake answer so P3 can build the UI before the backend exists.

---

## P1: core (`researchiq/`)

```python
# config.py
settings.LLM_PROVIDER, settings.LLM_MODEL, settings.LLM_API_KEY
settings.DATA_DIR = Path("data"), settings.INDEX_DIR, settings.FIGURES_DIR, settings.PROFILES_DIR, settings.LOG_DIR

# errors.py
class UserInputError(Exception)        # safe message shown to the user as-is
class LLMUnavailable(Exception)
class LLMBadOutput(Exception)
def safe_error(exc: Exception) -> str  # logs full detail to logs/, returns "Something went wrong (ref: a91f)"

# catalogue.py
def load_catalogue() -> list[PaperMeta]
def match_papers(text: str) -> list[str]   # fuzzy match titles / short names / "P3" → paper_ids

# query/llm.py
def complete_json(system: str, user: str, schema: type[T],
                  images: list[str] | None = None, max_tokens: int = 1500) -> T
    # timeout, 2 retries with backoff, one JSON-repair retry; raises LLMUnavailable / LLMBadOutput

# query/prompt_builder.py
def build_messages(task: str, question: str, sources: list[SourceItem]) -> tuple[str, str]
    # returns (system, user); system has the untrusted-content rule; sources wrapped in <source> tags

# query/trust_gate.py
def validate_question(question: str) -> str   # cleaned question, or raises UserInputError

# query/router.py
def route(question: str) -> Route             # classifier + rules + entity extraction + fallback
# DECISION (solo build): router = keyword/regex rules + entity extraction; only ambiguous questions go to ONE
# strict-JSON LLM call (question text only, never paper text). No trained classifier; train_router() is a no-op.
def train_router() -> None                    # fits on eval/router_train.yaml, saves to data/router.pkl

# output_gate.py
def finalize(draft: AnswerDraft, route: Route) -> Answer

# service.py   ← the ONLY entry point the UI and eval call
def answer_question(question: str) -> Answer  # trust gate → route → workflow → output gate; never raises (errors become an Answer with a safe message)
def ingest(paths: list[Path], use_llm: bool = True) -> IngestReport
```

## P2: ingestion + stores

```python
# ingest/file_gate.py
def check_pdf(path: Path) -> None              # raises UserInputError with a safe reason
def scan_injection(text: str) -> bool          # True if the text looks like an instruction to the model

# ingest/pipeline.py
def ingest_paths(paths: list[Path], use_llm: bool = True) -> IngestReport
# CLI: uv run python -m researchiq.ingest.pipeline data/pdfs [--no-llm]

# stores/index.py
def build_index(chunks: list[Chunk], cards: list[FigureCard]) -> None
def search(query: str, k: int = 8, paper_ids: list[str] | None = None,
           types: list[str] | None = None) -> list[ScoredChunk]       # hybrid BM25 + vectors, RRF
def get_chunks(ids: list[str]) -> list[Chunk]
def get_paper_chunks(paper_id: str, sections: list[str] | None = None) -> list[Chunk]

# stores/figure_store.py
def get_figure(paper_id: str, label: str) -> FigureCard | None       # label like "Figure 3" / "Table 2"
def search_figures(query: str, paper_id: str | None = None, k: int = 3) -> list[FigureCard]
def list_figures(paper_id: str, kind: str | None = None) -> list[FigureCard]

# stores/profile_store.py
def get_profile(paper_id: str) -> PaperProfile | None
def all_profiles() -> list[PaperProfile]
def benchmark_table() -> list[BenchmarkRow]
def save_profile(profile: PaperProfile) -> None

# Internal ingestion hooks (called by ingest/pipeline.py)
# ingest/figures.py
def extract_figures(pdf_path: Path, paper_id: str, use_llm: bool = True) -> list[FigureCard]
# ingest/profiles.py
def build_profile(paper_id: str, chunks: list[Chunk]) -> PaperProfile | None   # only called when use_llm
# stores/figure_store.py
def save_cards(paper_id: str, cards: list[FigureCard]) -> None
# build_index(chunks, cards) also indexes each card (caption + description + referring text) as a Chunk
# with id = card.id and type = "table" if card.kind == "table" else "figure".
```

## P3: workflows

```python
# workflows/ask.py, compare.py, visual.py: same signature for all three (W4 synthesize dropped for time)
def run(question: str, route: Route) -> AnswerDraft
# Hand-back rule: if a workflow cannot do its job (figure not found, only one paper),
# it calls workflows.ask.run(question, route_with_note) once and returns that.
```

Every workflow must:
- get evidence only via the store functions above;
- build prompts only via `prompt_builder.build_messages`;
- call the LLM only via `llm.complete_json` with a Pydantic schema;
- list every evidence id it showed the LLM in `evidence_ids`.

## P5: evaluation metrics

```python
# eval/metrics.py: pure functions, no project imports
def source_matches(retrieved_id: str, expected_id: str) -> bool
    # True if retrieved_id == expected_id, or retrieved_id starts with expected_id + "-"
    # e.g. expected "P3-p5" matches retrieved "P3-p5-c2"; expected "P3-fig2" matches "P3-fig2"
def recall_at_k(retrieved: list[str], expected: list[str], k: int = 5) -> float
def reciprocal_rank(retrieved: list[str], expected: list[str]) -> float
def mean(values: list[float]) -> float
```

## Data file formats

**`data/catalogue.csv`** (P4): columns exactly as in `PaperMeta`. `paper_id` = `P1`…`P10`; `filename` = `P1.pdf` etc.

**`eval/router_train.yaml` / `router_test.yaml`** (P4):
```yaml
- question: "Compare the architectures of Self-RAG and CRAG"
  workflow: compare
  mode: named_papers
```

**`eval/questions.yaml`** (P5):
```yaml
- id: Q01
  category: factual            # factual | compare | visual | synthesis (answered by ask) | missing | injection
  question: "Which retriever does P3 use?"
  expected_key_facts: ["dense retriever", "Contriever"]
  expected_sources: ["P3-p4"]  # page-level "P3-p4" or figure-level "P3-fig2"
  expected_route: {workflow: ask, mode: answer}
  notes: ""
```

**`data/paper_notes.md`** (P4): per paper, its architecture figure (label + page), one key chart, one key table, the benchmarks it reports, and its stated limitations, each with page numbers.

## Shared data artefacts (NOT in git)
- `data/pdfs/`: P4 downloads and shares via the team Drive folder; everyone copies into `data/pdfs/`.
- `data/index/`, `data/figures/`, `data/profiles/`: P2 runs the full LLM ingestion **once**, zips these three folders, and shares them on the Drive as `stores_<time>.zip`. Others unzip instead of re-running, which saves API cost and time.

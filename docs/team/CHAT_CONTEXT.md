# Paste this whole message into your AI chat first

You are helping me (a hackathon team member) with content for a project. Read this context and wait for my task. Rules for you: do not invent research papers, authors, page numbers or results. If you don't know something, say so. I will verify everything you write.

## Project: ResearchIQ
A multimodal AI research assistant built in a 4-hour hackathon by 5 people. It works over a fixed collection of 8–10 research papers on ONE topic (default: Advanced Retrieval-Augmented Generation, RAG). It must:
- answer questions using evidence from the papers, with citations (paper + page, and figure/table where relevant);
- compare papers (objective, method, architecture, datasets, metrics, results, limitations);
- interpret figures, charts, diagrams and tables;
- synthesize the collection (main problems, recurring limitations, inconsistent claims, research directions);
- say clearly when the papers do not contain enough evidence;
- resist prompt injection hidden inside papers; never execute model output; keep secrets out of the code.

## How it works
1. **Ingestion (once per paper):** file gate (validates PDFs, flags injection-like text) → parse with PyMuPDF (text, sections, captions) → section-based chunks + "figure cards" (cropped image, caption, the paragraphs that mention the figure, and a vision-model description) → "paper profiles" (one LLM call per paper: problem, approach, datasets, benchmark results, limitations; every field keeps its source chunk id).
2. **Stores:** chunk index (BM25 keyword search + vector search, merged), figure cards, paper profiles + a benchmark table.
3. **Query (per question):** trust gate (validates the question; all paper text is wrapped as untrusted) → router (a small embedding classifier + keyword rules picks a workflow and mode; low confidence → W1 Ask) → one of four workflows → output gate (removes invalid citations, labels each claim, abstains when evidence is weak, safe error messages) → Streamlit UI.
4. **Evaluation (offline):** a labelled question set runs through the same pipeline; we report Recall@5, MRR, route accuracy, and manual scores for correctness, groundedness and citation accuracy, plus failure cases.

## Workflows and modes
| Workflow | Modes | Handles |
|---|---|---|
| ask | `answer`, `evidence_check` | targeted factual questions; "is there enough evidence / what is missing?" |
| compare | `named_papers`, `by_benchmark` | "compare Paper A and B (incl. architecture diagrams)"; "which papers report results on the same benchmark?" |
| visual | `chart`, `diagram`, `table` | "explain the trend in Figure 3"; "what does Table 2 show, relate to the conclusions" |
| synthesize | `overview`, `limitations`, `conflicts`, `directions` | main problems and approaches; recurring limitations; inconsistent claims; research directions |

## IDs and formats
- Papers: `P1`…`P10`. Chunks: `P3-p5-c2` (paper 3, page 5, chunk 2). Figures: `P3-fig2`. Tables: `P3-tab1`.
- Expected sources in evaluation are written at page level (`P3-p5`) or figure level (`P3-fig2`); a retrieved chunk `P3-p5-c2` counts as matching `P3-p5`.
- Every answer claim is labelled `paper_finding`, `model_interpretation` or `ai_suggestion`.

## Data file formats
`data/catalogue.csv` columns:
`paper_id,title,short_name,authors,year,source_site,identifier,url,filename,licence,is_foundational,has_visuals`

`eval/router_train.yaml` / `eval/router_test.yaml`:
```yaml
- question: "Compare the retrieval strategies of Self-RAG and CRAG"
  workflow: compare
  mode: named_papers
```

`eval/questions.yaml`:
```yaml
- id: Q01
  category: factual            # factual | compare | visual | synthesis | missing | injection
  question: "Which retriever does P3 use?"
  expected_key_facts: ["dense retriever", "Contriever"]
  expected_sources: ["P3-p4"]
  expected_route: {workflow: ask, mode: answer}
  notes: ""
```

## Challenge rules that matter for content
- Papers: 8–10 on one topic, preferably Jan 2025 – Nov 2026, from at least two of arXiv / ACL Anthology / CVF Open Access / OpenReview / PMLR; ≥5 with meaningful visuals; ≥3 original research papers with experiments; freely accessible; no fabricated papers.
- Evaluation: ≥15 questions incl. single-paper facts, cross-paper comparison/synthesis, ≥3 figure/table questions, ≥1 question the papers cannot answer, ≥1 prompt-injection test; record expected answer and source, actual output, result; ≥2 retrieval metrics; describe how correctness, groundedness and citation accuracy were judged; ≥2 failure cases with improvements; never report a metric that wasn't actually run; LLM-as-judge is not ground truth.
- README must include: problem, topic, features, architecture diagram, prerequisites, setup and run, paper catalogue, evaluation results, design decisions, limitations, risks, improvements, team members, acknowledgement of AI assistance.

## Tech stack
Python 3.12 (uv), Streamlit, PyMuPDF, sentence-transformers (all-MiniLM-L6-v2), Chroma, rank_bm25, scikit-learn, Pydantic, pytest, one hosted vision-capable LLM.

Wait for my task.

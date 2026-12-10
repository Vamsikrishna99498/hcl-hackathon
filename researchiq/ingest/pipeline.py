"""Ingestion pipeline. Owner: P2.

CLI: uv run python -m researchiq.ingest.pipeline data/pdfs [--no-llm]

Per file: file gate -> parse -> chunk -> figure cards -> (profile if use_llm).
After all files: one build_index call over the new chunks and cards.
One failing file never stops the others; it is reported in IngestReport.failed
with a safe reason, and full detail goes to the log only.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

from researchiq.errors import UserInputError
from researchiq.ingest import file_gate
from researchiq.ingest.chunk import chunk_paper
from researchiq.ingest.parse import parse_pdf
from researchiq.schemas import Chunk, FigureCard, IngestReport, PaperMeta
from researchiq.stores import index

log = logging.getLogger("researchiq.ingest")

_PAPER_ID_RE = re.compile(r"^P\d+$")
GENERIC_FAILURE = "could not be processed"


def _ensure_log_handler() -> None:
    """Make sure the 'researchiq' logger writes to logs/ (set up by errors.py)."""
    try:
        from researchiq import errors

        errors._logger()
    except Exception:  # logging must never break ingestion
        pass


def _catalogue() -> list[PaperMeta]:
    try:
        from researchiq.catalogue import load_catalogue

        return load_catalogue()
    except NotImplementedError:
        return []
    except Exception:
        log.warning("catalogue could not be loaded", exc_info=True)
        return []


def _next_free_id(used: set[str]) -> str:
    n = 1
    while f"P{n}" in used:
        n += 1
    return f"P{n}"


def _resolve_id_and_title(path: Path, catalogue: list[PaperMeta], used: set[str]) -> tuple[str, str]:
    by_file = {m.filename.lower(): m for m in catalogue}
    by_id = {m.paper_id: m for m in catalogue}
    row = by_file.get(path.name.lower())
    if _PAPER_ID_RE.match(path.stem):
        paper_id = path.stem
        row = row or by_id.get(paper_id)
    elif row is not None:
        paper_id = row.paper_id
    else:
        paper_id = _next_free_id(used | set(by_id))
    title = row.title if row is not None and row.title else path.stem
    return paper_id, title


def _extract_cards(path: Path, paper_id: str, use_llm: bool) -> list[FigureCard]:
    try:
        from researchiq.ingest import figures

        return figures.extract_figures(path, paper_id, use_llm)
    except NotImplementedError:
        log.info("figure extraction not implemented; skipping for %s", paper_id)
    except Exception:
        log.warning("figure extraction failed for %s", paper_id, exc_info=True)
    return []


def _save_cards(paper_id: str, cards: list[FigureCard]) -> None:
    try:
        from researchiq.stores import figure_store

        figure_store.save_cards(paper_id, cards)
    except NotImplementedError:
        log.info("figure_store.save_cards not implemented; skipping for %s", paper_id)
    except Exception:
        log.warning("saving figure cards failed for %s", paper_id, exc_info=True)


def _build_profile(paper_id: str, chunks: list[Chunk]) -> None:
    try:
        from researchiq.ingest import profiles
        from researchiq.stores import profile_store

        profile = profiles.build_profile(paper_id, chunks)
        if profile is not None:
            profile_store.save_profile(profile)
    except NotImplementedError:
        log.info("profiles not implemented; skipping for %s", paper_id)
    except Exception:
        log.warning("profile build failed for %s", paper_id, exc_info=True)


def ingest_paths(paths: list[Path], use_llm: bool = True) -> IngestReport:
    """Gate, parse, chunk, describe figures, build profiles and index the given PDFs."""
    _ensure_log_handler()
    catalogue = _catalogue()
    used: set[str] = set(index.list_paper_ids())

    new_chunks: list[Chunk] = []
    new_cards: list[FigureCard] = []
    titles: dict[str, str] = {}
    ok: list[str] = []
    ok_names: dict[str, str] = {}
    failed: list[tuple[str, str]] = []

    for raw_path in paths:
        path = Path(raw_path)
        name = path.name
        try:
            file_gate.check_pdf(path)
            paper_id, title = _resolve_id_and_title(path, catalogue, used)
            parsed = parse_pdf(path, paper_id)
            chunks = chunk_paper(parsed)
            if parsed.unreadable_pages:
                log.info("paper=%s unreadable pages: %s", paper_id, parsed.unreadable_pages)
            if not chunks:
                raise UserInputError("No readable text found in the PDF (scanned or image-only?).")
            cards = _extract_cards(path, paper_id, use_llm)
            _save_cards(paper_id, cards)
            if use_llm:
                _build_profile(paper_id, chunks)
        except UserInputError as exc:
            log.info("rejected %s: %s", name, exc)
            failed.append((name, str(exc)))
            continue
        except Exception:
            log.exception("ingestion failed for %s", name)
            failed.append((name, GENERIC_FAILURE))
            continue
        used.add(paper_id)
        titles[paper_id] = title
        new_chunks.extend(chunks)
        new_cards.extend(cards)
        ok.append(paper_id)
        ok_names[paper_id] = name
        log.info("ingested %s as %s: %d chunks, %d cards", name, paper_id, len(chunks), len(cards))

    if ok:
        try:
            index.build_index(new_chunks, new_cards, titles=titles)
        except Exception:
            log.exception("index build failed")
            failed.extend((ok_names[pid], GENERIC_FAILURE) for pid in ok)
            return IngestReport(ok=[], failed=failed, n_chunks=0, n_figures=0)

    return IngestReport(ok=ok, failed=failed, n_chunks=len(new_chunks), n_figures=len(new_cards))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ResearchIQ stores from a folder of PDFs.")
    parser.add_argument("pdf_dir", type=Path)
    parser.add_argument("--no-llm", action="store_true", help="skip figure descriptions and profiles")
    args = parser.parse_args()
    report = ingest_paths(sorted(args.pdf_dir.glob("*.pdf")), use_llm=not args.no_llm)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

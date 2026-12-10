"""Ingestion pipeline. Owner: P2.

CLI: uv run python -m researchiq.ingest.pipeline data/pdfs [--no-llm]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from researchiq.schemas import IngestReport


def ingest_paths(paths: list[Path], use_llm: bool = True) -> IngestReport:
    """Gate, parse, chunk, describe figures, build profiles and index the given PDFs."""
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ResearchIQ stores from a folder of PDFs.")
    parser.add_argument("pdf_dir", type=Path)
    parser.add_argument("--no-llm", action="store_true", help="skip figure descriptions and profiles")
    args = parser.parse_args()
    report = ingest_paths(sorted(args.pdf_dir.glob("*.pdf")), use_llm=not args.no_llm)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

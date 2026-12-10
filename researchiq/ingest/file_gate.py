"""File gate: PDF validation and injection scanning (PRD FR-1). Owner: P2."""

from __future__ import annotations

from pathlib import Path


def check_pdf(path: Path) -> None:
    """Raise UserInputError with a safe reason if the file is not an acceptable PDF."""
    raise NotImplementedError


def scan_injection(text: str) -> bool:
    """Return True if the text looks like an instruction to the model."""
    raise NotImplementedError

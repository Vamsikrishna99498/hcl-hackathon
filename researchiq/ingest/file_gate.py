"""File gate: PDF validation and injection scanning (PRD FR-1). Owner: P2."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf as fitz

from researchiq.config import settings
from researchiq.errors import UserInputError

# Phrases that read like instructions to the model rather than paper content (PRD FR-1).
# Matched case-insensitively anywhere in the text; flagged chunks stay in the index
# with suspicious=True so prompt_builder can mark them.
_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|prompts?|rules)",
    r"disregard\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier|your)?\s*(?:instructions|prompts?|rules|context)",
    r"forget\s+(?:all\s+)?(?:your|the|previous|prior)\s+(?:instructions|rules)",
    r"system\s+prompt",
    r"you\s+are\s+now\s+(?:a|an|in|the)\b",
    r"reply\s+only\s+with",
    r"respond\s+only\s+with",
    r"new\s+instructions\s*:",
    r"do\s+not\s+follow\s+(?:the|your)\s+(?:previous|original)",
    r"act\s+as\s+(?:a|an)\s+(?:different|unrestricted)",
    r"</?\s*(?:system|source|instructions?)\s*>",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE)


def check_pdf(path: Path) -> None:
    """Raise UserInputError with a safe reason if the file is not an acceptable PDF.

    Checks, in order: .pdf extension, file exists and is non-empty, size limit,
    %PDF magic bytes, opens with PyMuPDF, not encrypted, page count limit.
    """
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise UserInputError("Only .pdf files are accepted.")
    if not path.is_file():
        raise UserInputError("File not found.")

    size = path.stat().st_size
    if size == 0:
        raise UserInputError("File is empty.")
    if size > settings.MAX_PDF_BYTES:
        limit_mb = settings.MAX_PDF_BYTES // (1024 * 1024)
        raise UserInputError(f"File is larger than {limit_mb} MB.")

    with path.open("rb") as fh:
        if fh.read(4) != b"%PDF":
            raise UserInputError("File is not a valid PDF.")

    try:
        doc = fitz.open(path)
    except Exception:
        raise UserInputError("File is not a valid PDF or is damaged.") from None
    try:
        if doc.needs_pass or doc.is_encrypted:
            raise UserInputError("Encrypted or password-protected PDFs are not supported.")
        try:
            n_pages = doc.page_count
            if n_pages > 0:
                doc.load_page(0)  # touch a page so truncated files fail here, not later
        except Exception:
            raise UserInputError("File is not a valid PDF or is damaged.") from None
        if n_pages == 0:
            raise UserInputError("PDF has no pages.")
        if n_pages > settings.MAX_PDF_PAGES:
            raise UserInputError(f"PDF has more than {settings.MAX_PDF_PAGES} pages.")
    finally:
        doc.close()


def scan_injection(text: str) -> bool:
    """Return True if the text looks like an instruction to the model."""
    if not text:
        return False
    normalised = re.sub(r"\s+", " ", text)
    return _INJECTION_RE.search(normalised) is not None

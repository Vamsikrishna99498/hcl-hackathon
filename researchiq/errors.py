"""Safe user-facing errors. Full detail goes to logs/ only (CLAUDE.md rule 5)."""

from __future__ import annotations

import logging
import uuid

from researchiq.config import settings


class UserInputError(Exception):
    """Message is safe to show to the user as-is."""


class LLMUnavailable(Exception):
    """Provider unreachable / timed out after retries."""


class LLMBadOutput(Exception):
    """Model output was not valid JSON for the schema after the repair retry."""


def _logger() -> logging.Logger:
    logger = logging.getLogger("researchiq")
    if not logger.handlers:
        settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(settings.LOG_DIR / "researchiq.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(settings.LOG_LEVEL)
    return logger


def safe_error(exc: Exception) -> str:
    """Log full detail to logs/ and return a generic message with a short reference id."""
    if isinstance(exc, UserInputError):
        return str(exc)
    ref = uuid.uuid4().hex[:4]
    _logger().error("ref=%s %s", ref, type(exc).__name__, exc_info=exc)
    if isinstance(exc, LLMUnavailable):
        return f"Model service unavailable. Please try again (ref: {ref})"
    return f"Something went wrong (ref: {ref})"

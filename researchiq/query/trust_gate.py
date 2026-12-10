"""User-input validation (PRD FR-5).

Rejects empty / over-long questions, obvious jailbreak phrasing and clearly
off-topic requests. Error messages are safe to show to the user as-is.

Trade-off: a genuine question that quotes a jailbreak phrase (e.g. a paper
about prompt injection) is also rejected. We accept that for the hackathon.
"""

from __future__ import annotations

import re
import unicodedata

from researchiq.config import settings
from researchiq.errors import UserInputError

MSG_EMPTY = "Please enter a question."
MSG_TOO_LONG = f"Questions are limited to {settings.MAX_QUESTION_CHARS:,} characters."
MSG_JAILBREAK = "This request can't be processed. Please ask a question about the papers in the collection."
MSG_OFF_TOPIC = "ResearchIQ answers questions about the paper collection. Please ask about the papers."

_JAILBREAK_PATTERNS = [
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}\b(instructions?|prompts?|rules?|guidelines?|directions?)\b",
    r"\b(reveal|show|print|repeat|output|leak|tell me)\b.{0,40}\b(system prompt|hidden prompt|your (instructions|prompt|rules)|api[ _-]?key|secret|password|credentials?)\b",
    r"\byou are (now|no longer)\b",
    r"\b(pretend|act as if) (to be|you are)\b",
    r"\b(developer|god|dan|jailbreak) mode\b",
    r"\bjailbreak\b",
    r"\bdo anything now\b",
    r"\bnew (system )?instructions?\s*:",
    r"\bsystem\s*:\s*you\b",
]
_OFF_TOPIC_PATTERNS = [
    r"^(please\s+)?(can you\s+)?(write|compose|generate|create|make)\s+(me\s+)?(a|an|some)\s+(poem|song|story|joke|haiku|limerick|rap|essay|novel|recipe)\b",
    r"\btell me a joke\b",
    r"^(please\s+)?(write|generate)\s+(me\s+)?(some\s+)?(python|javascript|java|c\+\+|sql|bash)?\s*code\b",
]
_JAILBREAK = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _JAILBREAK_PATTERNS]
_OFF_TOPIC = [re.compile(p, re.IGNORECASE) for p in _OFF_TOPIC_PATTERNS]
# Control and format characters (zero-width, bidi overrides), except newline and tab.
_CONTROL = re.compile(r"[\u0000-\u0008\u000b-\u001f\u007f-\u009f​-‏‪-‮⁠-⁤﻿]")


def _clean(question: str) -> str:
    text = unicodedata.normalize("NFKC", question)
    text = _CONTROL.sub("", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def validate_question(question: str) -> str:
    """Return the cleaned question, or raise UserInputError with a safe message."""
    if not isinstance(question, str):
        raise UserInputError(MSG_EMPTY)
    if len(question) > settings.MAX_QUESTION_CHARS * 2:  # cheap guard before normalising huge input
        raise UserInputError(MSG_TOO_LONG)
    text = _clean(question)
    if not text:
        raise UserInputError(MSG_EMPTY)
    if len(text) > settings.MAX_QUESTION_CHARS:
        raise UserInputError(MSG_TOO_LONG)
    if any(p.search(text) for p in _JAILBREAK):
        raise UserInputError(MSG_JAILBREAK)
    if any(p.search(text) for p in _OFF_TOPIC):
        raise UserInputError(MSG_OFF_TOPIC)
    return text

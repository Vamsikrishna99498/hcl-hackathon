"""The single LLM wrapper. All model calls go through complete_json (PRD FR-9).

- Provider: Groq (settings.LLM_PROVIDER == "groq").
- JSON mode + Pydantic validation; one repair retry on invalid output.
- Timeout per call, 2 retries with exponential backoff on transient errors.
- Images are sent as base64 data URLs (vision-capable model required).
- Never logs the API key, prompts or paper text; only sizes, error types and timings.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from researchiq.config import settings
from researchiq.errors import LLMBadOutput, LLMUnavailable

T = TypeVar("T", bound=BaseModel)

log = logging.getLogger("researchiq.llm")

MAX_RETRIES = 2
BACKOFF_S = 1.5
MAX_IMAGES = 5  # Groq limit per request
MAX_IMAGE_BYTES = 4 * 1024 * 1024  # Groq limit for base64 images
_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}

JSON_INSTRUCTION = (
    "Respond with ONLY one JSON object, no prose and no code fences. "
    "It must validate against this JSON Schema:\n{schema}"
)
REPAIR_INSTRUCTION = (
    "Your previous reply was not valid JSON for the schema. Problems: {problems}\n"
    "Return ONLY the corrected JSON object."
)


@lru_cache(maxsize=1)
def _client() -> Any:
    """Build the provider client once. Raises LLMUnavailable if not configured."""
    if settings.LLM_PROVIDER != "groq":
        # TODO: add other providers only if the team switches away from Groq.
        raise LLMUnavailable(f"unsupported LLM_PROVIDER {settings.LLM_PROVIDER!r}")
    if not settings.LLM_API_KEY or settings.LLM_API_KEY == "replace-me":
        raise LLMUnavailable("LLM_API_KEY is not set")
    if not settings.LLM_MODEL:
        raise LLMUnavailable("LLM_MODEL is not set")
    from groq import Groq

    # max_retries=0: we do our own retries so the policy is explicit and testable.
    return Groq(api_key=settings.LLM_API_KEY, timeout=settings.LLM_TIMEOUT_S, max_retries=0)


def _is_transient(exc: Exception) -> bool:
    import groq

    if isinstance(exc, (groq.APIConnectionError, groq.APITimeoutError, groq.RateLimitError)):
        return True
    return isinstance(exc, groq.APIStatusError) and exc.status_code >= 500


def _call(messages: list[dict], max_tokens: int) -> str:
    """One chat completion with retries. Returns the raw text content."""
    client = _client()
    last: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        start = time.monotonic()
        try:
            resp = client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0,
                max_completion_tokens=max_tokens,
            )
            log.info("llm ok attempt=%d secs=%.1f", attempt, time.monotonic() - start)
            return resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001 - classify below, never leak to the user
            last = exc
            if not _is_transient(exc):
                if _is_json_validation_failure(exc):
                    # Groq rejects replies that aren't valid JSON in JSON mode: treat like bad output.
                    return ""
                log.error("llm failed attempt=%d type=%s", attempt, type(exc).__name__)
                raise LLMUnavailable(type(exc).__name__) from exc
            log.warning("llm transient attempt=%d type=%s", attempt, type(exc).__name__)
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_S * (2**attempt))
    raise LLMUnavailable(type(last).__name__) from last


def _is_json_validation_failure(exc: Exception) -> bool:
    import groq

    return isinstance(exc, groq.BadRequestError) and "json_validate_failed" in str(getattr(exc, "body", "") or exc)


def _image_part(path: str) -> dict:
    p = Path(path)
    mime = _MIME.get(p.suffix.lower())
    if mime is None or not p.is_file():
        raise LLMBadOutput(f"unusable image file type={p.suffix!r}")
    data = p.read_bytes()
    if len(data) * 4 / 3 > MAX_IMAGE_BYTES:
        raise LLMBadOutput("image too large for the model")
    b64 = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _user_content(user: str, images: list[str] | None) -> str | list[dict]:
    if not images:
        return user
    parts: list[dict] = [{"type": "text", "text": user}]
    parts += [_image_part(p) for p in images[:MAX_IMAGES]]
    return parts


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _parse(raw: str, schema: type[T]) -> T:
    """Parse raw model text into schema. Raises ValueError / ValidationError."""
    text = _FENCE.sub("", raw.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object in reply")
    return schema.model_validate(json.loads(text[start : end + 1]))


def _problems(exc: Exception) -> str:
    """Short description of what was wrong, without echoing the input back."""
    if isinstance(exc, ValidationError):
        errs = exc.errors(include_input=False, include_url=False)
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'root'}: {e['msg']}" for e in errs[:8])
    return str(exc)[:200]


def complete_json(
    system: str,
    user: str,
    schema: type[T],
    images: list[str] | None = None,
    max_tokens: int = 1500,
) -> T:
    """Call the LLM and parse its JSON output into schema. Timeout, 2 retries, one repair retry.

    Raises LLMUnavailable / LLMBadOutput.
    """
    schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
    messages = [
        {"role": "system", "content": f"{system}\n\n{JSON_INSTRUCTION.format(schema=schema_json)}"},
        {"role": "user", "content": _user_content(user, images)},
    ]
    raw = _call(messages, max_tokens)
    try:
        return _parse(raw, schema)
    except (ValueError, ValidationError) as exc:
        log.warning("llm bad json, repairing: %s", type(exc).__name__)
        repair = messages + [
            {"role": "assistant", "content": raw[:4000] or "(empty)"},
            {"role": "user", "content": REPAIR_INSTRUCTION.format(problems=_problems(exc))},
        ]
        raw2 = _call(repair, max_tokens)
        try:
            return _parse(raw2, schema)
        except (ValueError, ValidationError) as exc2:
            log.error("llm bad json after repair: %s", type(exc2).__name__)
            raise LLMBadOutput(schema.__name__) from exc2

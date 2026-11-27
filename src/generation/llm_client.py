"""LLM client interface, error types, and a robust JSON-object extractor."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

_DECODER = json.JSONDecoder()
_OBJECT_START = re.compile(r'\{\s*"')


class LLMError(RuntimeError):
    """An LLM call failed or returned an unusable response.

    ``raw_text`` carries the model output (if any) so callers can log what was returned.
    """

    def __init__(self, message: str = "", raw_text: str = "") -> None:
        super().__init__(message)
        self.raw_text = raw_text


class MissingAPIKeyError(LLMError):
    """No API key is configured for a hosted LLM provider."""


class LLMClient(ABC):
    """A chat model that returns exactly one JSON object per call."""

    model: str = ""

    @abstractmethod
    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]:
        """Return ``(parsed_json_object, raw_text)``; raise LLMError on failure."""


def _object_end(text: str, start: int) -> int:
    """Index just past the ``}`` that closes the brace at ``start``; -1 if it never closes.

    Braces inside double-quoted strings (with backslash escapes) are ignored.
    """
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        char = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return -1


def parse_json_object(text: str | None) -> dict:
    """Return the first complete top-level JSON object in ``text``.

    Tolerates markdown code fences, leading/trailing prose (including prose braces), and
    braces inside JSON strings. A JSON-looking candidate (``{"``) that fails to decode is
    skipped as a whole, so an object nested inside an invalid or truncated outer object is
    never returned in its place. Raises LLMError (with ``raw_text``) when no object can be
    decoded or a JSON object is truncated.
    """
    if not text or not text.strip():
        raise LLMError("empty LLM response", raw_text=text or "")
    start = text.find("{")
    while start != -1:
        try:
            return _DECODER.raw_decode(text, start)[0]
        except (ValueError, RecursionError):  # JSONDecodeError, int digit limit, deep nesting
            if not _OBJECT_START.match(text, start):  # prose brace: try the next one
                start = text.find("{", start + 1)
                continue
            end = _object_end(text, start)
            if end == -1:
                raise LLMError("truncated JSON object in LLM response", raw_text=text) from None
            start = text.find("{", end)
    raise LLMError("no valid JSON object found in LLM response", raw_text=text)

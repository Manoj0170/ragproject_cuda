"""Grounded answer generation with validation of the response and its cited source ids.

The generator receives only a question and retrieved chunks. It never receives
annotations, gold answers, categories, or relevance labels (spec section 0).

Validation guarantees a consistent ``(answer, supported)`` pair:
- schema/type violations (non-object, missing keys, non-string ``answer``, unrecognised
  ``supported``) and LLM errors -> ``supported=False`` + ``parse_error``;
- ``supported=true`` with an empty or insufficient-evidence answer, or with no valid
  cited chunk id -> ``supported=False`` + ``parse_error`` describing the contradiction;
- whenever the result is not supported, ``answer`` is INSUFFICIENT_EVIDENCE_MESSAGE and
  ``source_chunk_ids``/``document_ids`` are empty (the model text stays in raw_response).
"""
from __future__ import annotations

import re
import time

from src.data.schemas import GeneratedAnswer, RetrievedChunk
from src.generation.llm_client import LLMClient, LLMError, MissingAPIKeyError
from src.generation.prompts import (
    ANSWER_SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    build_answer_prompt,
)

REQUIRED_KEYS = ("answer", "supported")
_TRUE_STRINGS = frozenset({"true", "yes", "y", "1"})
_FALSE_STRINGS = frozenset({"false", "no", "n", "0"})


def parse_bool(value: object) -> bool | None:
    """Interpret an LLM-provided flag; None when it is not a recognisable boolean.

    Accepts JSON booleans, the numbers 0/1, and true/false-like strings.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value) if value in (0, 1) else None  # NaN/inf are not in (0, 1)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_STRINGS:
            return True
        return False if text in _FALSE_STRINGS else None
    return None


def coerce_ids(value: object) -> list[str]:
    """Normalise cited ids to a de-duplicated list of non-empty strings (order kept)."""
    if value is None:
        return []
    if isinstance(value, str):
        items: list[object] = re.split(r"[,\s]+", value)
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = [value]
    return list(dict.fromkeys(s for s in (str(item).strip() for item in items) if s))


def _canonical(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .\"'")


def states_insufficient_evidence(answer: str) -> bool:
    """True if the answer is (or opens with) the insufficient-evidence message."""
    return _canonical(answer).startswith(_canonical(INSUFFICIENT_EVIDENCE_MESSAGE))


def _schema_problems(parsed: object) -> list[str]:
    """Schema/type violations of the answer JSON (empty list when well-formed)."""
    if not isinstance(parsed, dict):
        return ["response is not a JSON object"]
    missing = [key for key in REQUIRED_KEYS if key not in parsed]
    if missing:
        return [f"response JSON missing keys: {missing}"]
    problems: list[str] = []
    if not isinstance(parsed["answer"], str):
        problems.append(f"'answer' must be a string, got {type(parsed['answer']).__name__}")
    if parse_bool(parsed["supported"]) is None:
        problems.append(f"'supported' must be a boolean, got {parsed['supported']!r}")
    return problems


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class AnswerGenerator:
    """Answers a question from the top retrieved chunks and validates the citations."""

    def __init__(self, llm: LLMClient, max_context_chunks: int = 5, temperature: float = 0.0,
                 max_tokens: int = 800) -> None:
        if max_context_chunks < 1:
            raise ValueError("max_context_chunks must be >= 1")
        self.llm = llm
        self.max_context_chunks = max_context_chunks
        self.temperature = temperature
        self.max_tokens = max_tokens

    def select_context(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """The chunks actually shown to the LLM: the first ``max_context_chunks`` in order."""
        return list(chunks[: self.max_context_chunks])

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        """Generate a grounded answer. MissingAPIKeyError propagates; other LLM errors are
        recorded as ``parse_error`` with ``supported=False``."""
        context = self.select_context(chunks)
        if not context:
            return GeneratedAnswer(question=question, answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                                   supported=False, model=self.llm.model)
        user = build_answer_prompt(question, context)
        start = time.perf_counter()
        try:
            parsed, raw = self.llm.chat_json(ANSWER_SYSTEM_PROMPT, user,
                                             temperature=self.temperature,
                                             max_tokens=self.max_tokens)
        except MissingAPIKeyError:
            raise
        except LLMError as exc:
            return GeneratedAnswer(
                question=question, answer=INSUFFICIENT_EVIDENCE_MESSAGE, supported=False,
                model=self.llm.model, raw_response=exc.raw_text,
                parse_error=f"{type(exc).__name__}: {exc}", latency_ms=_elapsed_ms(start),
            )
        return self._validate(question, context, parsed, raw, _elapsed_ms(start))

    def _validate(self, question: str, context: list[RetrievedChunk], parsed: object,
                  raw: str, latency_ms: float) -> GeneratedAnswer:
        problems = _schema_problems(parsed)
        fields = parsed if isinstance(parsed, dict) else {}
        doc_by_chunk = {chunk.chunk_id: chunk.document_id for chunk in context}
        cited = coerce_ids(fields.get("source_chunk_ids"))
        valid = [cid for cid in cited if cid in doc_by_chunk]

        answer = "" if problems else fields["answer"].strip()
        claimed = not problems and parse_bool(fields["supported"]) is True
        if claimed and (not answer or states_insufficient_evidence(answer)):
            problems.append("supported=true but the answer is empty or states insufficient "
                            "evidence")
        elif claimed and not valid:
            problems.append("supported=true but no valid source_chunk_ids were cited")
        supported = claimed and not problems
        if not supported:
            answer, valid = INSUFFICIENT_EVIDENCE_MESSAGE, []

        return GeneratedAnswer(
            question=question,
            answer=answer,
            supported=supported,
            source_chunk_ids=valid,
            document_ids=list(dict.fromkeys(doc_by_chunk[cid] for cid in valid)),
            invalid_source_ids=[cid for cid in cited if cid not in doc_by_chunk],
            model=self.llm.model,
            raw_response=raw,
            parse_error="; ".join(problems) or None,
            latency_ms=latency_ms,
        )

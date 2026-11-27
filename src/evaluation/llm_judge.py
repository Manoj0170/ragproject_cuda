"""LLM-as-judge: correctness (sees gold answers) and faithfulness (sees passages).

Evaluation side only. The judge may see ground truth; the generator never does.
Scores are validated and clamped to integers in [0, 4]; a failed call or an unusable
score yields ``None`` plus an ``error`` message instead of raising.
"""
from __future__ import annotations

import math
import re

from src.data.schemas import GeneratedAnswer, RetrievedChunk
from src.generation.llm_client import LLMClient, LLMError, MissingAPIKeyError
from src.generation.prompts import (
    CORRECTNESS_JUDGE_PROMPT,
    FAITHFULNESS_JUDGE_PROMPT,
    build_correctness_prompt,
    build_faithfulness_prompt,
)

MIN_SCORE, MAX_SCORE = 0, 4
# Placeholder "claims" judges emit when nothing is unsupported (compared after _canonical).
_NO_CLAIM = re.compile(
    r"-*|\[\]|none(?: found| identified)?|nothing|nil|null|n/?a|not applicable"
    r"|(?:there are )?no(?: unsupported)? claims?(?: (?:found|identified))?"
    r"|all claims are supported"
)


def parse_score(value: object) -> int | None:
    """Coerce a judge score to an int clamped to [0, 4]; None if not a finite number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        if match is None:
            return None
        value = float(match.group())  # huge digit strings overflow to inf: rejected below
    if isinstance(value, int):  # clamp before any float conversion (no OverflowError)
        return max(MIN_SCORE, min(MAX_SCORE, value))
    if isinstance(value, float) and math.isfinite(value):
        return max(MIN_SCORE, min(MAX_SCORE, math.floor(value + 0.5)))
    return None


def label_for_score(score: int) -> str:
    """Label implied by a correctness score (3-4 correct, 2 partial, 0-1 incorrect)."""
    if score >= 3:
        return "correct"
    return "partially_correct" if score == 2 else "incorrect"


def _canonical(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .,;:!\"'")


def coerce_claims(value: object) -> list[str]:
    """Normalise ``unsupported_claims`` to a list of real claim strings.

    Non-string items and "no claims" placeholders ("None.", "N/A", "No unsupported
    claims") are dropped.
    """
    items = value if isinstance(value, (list, tuple)) else [value]
    claims = (item.strip() for item in items if isinstance(item, str))
    return [claim for claim in claims if not _NO_CLAIM.fullmatch(_canonical(claim))]


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _answer_text(generated: str | GeneratedAnswer) -> str:
    return generated.answer if isinstance(generated, GeneratedAnswer) else generated


class LLMJudge:
    """Scores generated answers with an LLM at temperature 0."""

    def __init__(self, llm: LLMClient, max_tokens: int = 400) -> None:
        """``max_tokens`` defaults to configs/base.yaml ``generation.judge_max_tokens``;
        callers should pass the configured value explicitly."""
        self.llm = llm
        self.max_tokens = max_tokens

    def correctness(self, question: str, gold_answers: list[str],
                    generated: str | GeneratedAnswer) -> dict:
        """{"correctness": 0-4 | None, "label": str | None, "reason": str, "error": str | None}"""
        user = build_correctness_prompt(question, gold_answers, _answer_text(generated))
        try:
            parsed = self._call(CORRECTNESS_JUDGE_PROMPT, user)
        except MissingAPIKeyError:
            raise
        except LLMError as exc:
            return {"correctness": None, "label": None, "reason": "", "error": _describe(exc)}
        score = parse_score(parsed.get("correctness"))
        return {
            "correctness": score,
            # The rubric fixes the label per score, so it is derived, never taken from the LLM.
            "label": None if score is None else label_for_score(score),
            "reason": _text(parsed.get("reason")),
            "error": _score_error("correctness", parsed, score),
        }

    def faithfulness(self, question: str, generated: str | GeneratedAnswer,
                     chunks: list[RetrievedChunk]) -> dict:
        """{"faithfulness": 0-4 | None, "unsupported_claims": [str], "reason": str,
        "error": str | None}"""
        user = build_faithfulness_prompt(question, _answer_text(generated), chunks)
        try:
            parsed = self._call(FAITHFULNESS_JUDGE_PROMPT, user)
        except MissingAPIKeyError:
            raise
        except LLMError as exc:
            return {"faithfulness": None, "unsupported_claims": [], "reason": "",
                    "error": _describe(exc)}
        score = parse_score(parsed.get("faithfulness"))
        return {
            "faithfulness": score,
            # A failed judgment makes no claims (same as the LLMError path).
            "unsupported_claims": ([] if score is None
                                   else coerce_claims(parsed.get("unsupported_claims"))),
            "reason": _text(parsed.get("reason")),
            "error": _score_error("faithfulness", parsed, score),
        }

    def _call(self, system: str, user: str) -> dict:
        parsed, raw = self.llm.chat_json(system, user, temperature=0.0,
                                         max_tokens=self.max_tokens)
        if not isinstance(parsed, dict):
            raise LLMError("judge response is not a JSON object", raw_text=raw)
        return parsed


def _describe(exc: LLMError) -> str:
    return f"{type(exc).__name__}: {exc}"


def _score_error(key: str, parsed: dict, score: int | None) -> str | None:
    return None if score is not None else f"invalid {key} score: {parsed.get(key)!r}"

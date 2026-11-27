"""Offline tests for src/evaluation/llm_judge.py (scripted fake LLM, no network)."""
from __future__ import annotations

import json

import pytest

from src.config import load_config
from src.data.schemas import GeneratedAnswer
from src.evaluation.llm_judge import LLMJudge, coerce_claims, label_for_score, parse_score
from src.generation.llm_client import LLMError, MissingAPIKeyError
from src.generation.prompts import CORRECTNESS_JUDGE_PROMPT, FAITHFULNESS_JUDGE_PROMPT
from tests.test_generation import FakeLLM, make_chunk


def correctness_json(score: object, label: object = "correct", reason: str = "ok") -> str:
    return json.dumps({"correctness": score, "label": label, "reason": reason})


def faithfulness_json(score: object, claims: object = None, reason: str = "ok") -> str:
    return json.dumps({"faithfulness": score, "unsupported_claims": claims, "reason": reason})


# --------------------------------------------------------------------------- #
# correctness
# --------------------------------------------------------------------------- #

def test_correctness_valid_and_prompt_contents():
    llm = FakeLLM([correctness_json(4, "correct", " Matches gold. ")])
    result = LLMJudge(llm, max_tokens=123).correctness(
        "Which law governs?", ["the laws of the State of New York", "New York"],
        "New York law governs.",
    )
    assert result == {"correctness": 4, "label": "correct", "reason": "Matches gold.",
                      "error": None}
    call = llm.calls[0]
    assert call["temperature"] == 0.0  # FakeLLM records None unless passed explicitly
    assert call["max_tokens"] == 123
    assert call["system"] == CORRECTNESS_JUDGE_PROMPT
    assert "json" in call["system"] and "json" in call["user"]
    assert "Which law governs?" in call["user"]
    assert "1. the laws of the State of New York\n2. New York" in call["user"]
    assert "New York law governs." in call["user"]
    assert "chunk_id" not in call["user"]  # correctness judge sees no passages


def test_correctness_accepts_generated_answer_model_and_empty_gold():
    llm = FakeLLM([correctness_json(4)])
    generated = GeneratedAnswer(question="q", answer="Cannot be determined.", supported=False)
    LLMJudge(llm).correctness("q", [], generated)
    assert "Cannot be determined." in llm.calls[0]["user"]
    assert "(none" in llm.calls[0]["user"]


@pytest.mark.parametrize("raw_score,expected", [
    (7, 4), (-2, 0), (2.6, 3), (2.4, 2), ("3", 3), ("3/4", 3), ("score: 1", 1), (0, 0),
])
def test_correctness_score_is_clamped_to_int(raw_score, expected):
    result = LLMJudge(FakeLLM([correctness_json(raw_score)])).correctness("q", ["g"], "a")
    assert result["correctness"] == expected
    assert isinstance(result["correctness"], int)
    assert result["error"] is None


@pytest.mark.parametrize("raw_score", [None, "high", True, [3], float("nan")])
def test_correctness_invalid_score_returns_none_with_error(raw_score):
    llm = FakeLLM([{"correctness": raw_score, "label": "correct", "reason": "r"}])
    result = LLMJudge(llm).correctness("q", ["g"], "a")
    assert result["correctness"] is None
    assert "invalid correctness score" in result["error"]
    assert result["label"] is None  # a failed judgment must never count as "correct"


@pytest.mark.parametrize("label,score,expected", [
    ("incorrect", 4, "correct"),
    ("correct", 0, "incorrect"),
    ("partially_correct", 7, "correct"),    # clamped to 4
    ("correct", 2, "partially_correct"),
    ("Partially Correct", 1, "incorrect"),
    (None, 3, "correct"),
    ("banana", 2, "partially_correct"),
])
def test_correctness_label_is_derived_from_score(label, score, expected):
    result = LLMJudge(FakeLLM([correctness_json(score, label)])).correctness("q", ["g"], "a")
    assert result["label"] == expected
    assert result["error"] is None


def test_correctness_huge_integer_score_is_clamped_not_raised():
    raw = '{"correctness": ' + "9" * 400 + ', "label": "correct", "reason": "r"}'
    result = LLMJudge(FakeLLM([raw])).correctness("q", ["g"], "a")
    assert result["correctness"] == 4 and result["label"] == "correct"
    assert result["error"] is None


def test_default_max_tokens_matches_config():
    llm = FakeLLM([correctness_json(4)])
    judge = LLMJudge(llm)
    judge.correctness("q", ["g"], "a")
    assert judge.max_tokens == load_config()["generation"]["judge_max_tokens"]
    assert llm.calls[0]["max_tokens"] == judge.max_tokens


def test_correctness_bad_json_returns_error():
    result = LLMJudge(FakeLLM(["I think it is correct, score 4"])).correctness("q", ["g"], "a")
    assert result["correctness"] is None
    assert result["label"] is None
    assert result["error"].startswith("LLMError")


def test_correctness_llm_error_path():
    llm = FakeLLM([LLMError("timeout after 4 retries")])
    result = LLMJudge(llm).correctness("q", ["g"], "a")
    assert result == {"correctness": None, "label": None, "reason": "",
                      "error": "LLMError: timeout after 4 retries"}


def test_non_dict_judge_response_is_error():
    result = LLMJudge(FakeLLM([[4]])).correctness("q", ["g"], "a")
    assert result["correctness"] is None
    assert "not a JSON object" in result["error"]


def test_missing_api_key_propagates_from_judge():
    with pytest.raises(MissingAPIKeyError):
        LLMJudge(FakeLLM([MissingAPIKeyError("no key")])).correctness("q", ["g"], "a")
    with pytest.raises(MissingAPIKeyError):
        LLMJudge(FakeLLM([MissingAPIKeyError("no key")])).faithfulness("q", "a", [])


# --------------------------------------------------------------------------- #
# faithfulness
# --------------------------------------------------------------------------- #

def test_faithfulness_valid_and_prompt_contents():
    chunks = [make_chunk(0, "doc_a", text="Governed by New York law."), make_chunk(1, "doc_b")]
    llm = FakeLLM(["```json\n" + faithfulness_json(3, ["Term is 5 years"], "one gap") + "\n```"])
    result = LLMJudge(llm, max_tokens=77).faithfulness("Which law governs?",
                                                       "NY law; term is 5 years.", chunks)
    assert result == {"faithfulness": 3, "unsupported_claims": ["Term is 5 years"],
                      "reason": "one gap", "error": None}
    call = llm.calls[0]
    assert call["temperature"] == 0.0
    assert call["max_tokens"] == 77
    assert call["system"] == FAITHFULNESS_JUDGE_PROMPT
    assert "json" in call["system"]
    for chunk in chunks:
        assert chunk.chunk_id in call["user"]
        assert chunk.text in call["user"]
    assert "NY law; term is 5 years." in call["user"]


@pytest.mark.parametrize("claims,expected", [
    (None, []),
    ("none", []),
    ("N/A", []),
    (["None."], []),
    ("No unsupported claims", []),
    (["There are no unsupported claims found."], []),
    (["nothing", "-", "[]", "null"], []),
    (False, []),
    ([0, False, {"claim": "x"}, ["y"]], []),
    ("The cap is $1M", ["The cap is $1M"]),
    (["No consent is required for assignment."], ["No consent is required for assignment."]),
    (["None of the fees are refundable"], ["None of the fees are refundable"]),
    (["a", "  ", None, "b "], ["a", "b"]),
    ([], []),
])
def test_faithfulness_unsupported_claims_coercion(claims, expected):
    result = LLMJudge(FakeLLM([faithfulness_json(4, claims)])).faithfulness("q", "a", [])
    assert result["unsupported_claims"] == expected


def test_faithfulness_clamping_and_invalid_score():
    judge = LLMJudge(FakeLLM([faithfulness_json(9), faithfulness_json("unknown", ["x"])]))
    assert judge.faithfulness("q", "a", [])["faithfulness"] == 4
    invalid = judge.faithfulness("q", "a", [])
    assert invalid["faithfulness"] is None
    assert "invalid faithfulness score" in invalid["error"]
    assert invalid["unsupported_claims"] == []  # a failed judgment reports no claims


def test_faithfulness_bad_json_and_error_path():
    judge = LLMJudge(FakeLLM(['{"faithfulness": 4, "unsupported_claims": [', LLMError("boom")]))
    for _ in range(2):
        result = judge.faithfulness("q", "a", [make_chunk(0)])
        assert result["faithfulness"] is None
        assert result["unsupported_claims"] == []
        assert result["error"].startswith("LLMError")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def test_helpers():
    assert parse_score(False) is None
    assert parse_score(float("inf")) is None
    assert parse_score(10**400) == 4
    assert parse_score(-(10**400)) == 0
    assert parse_score("9" * 400) is None  # non-finite once converted
    assert [label_for_score(s) for s in range(5)] == [
        "incorrect", "incorrect", "partially_correct", "correct", "correct"]
    assert coerce_claims({"claim": "x"}) == []

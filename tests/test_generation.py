"""Offline tests for src/generation (scripted fake LLM, no network)."""
from __future__ import annotations

import inspect
import json

import pytest

from src.data.schemas import RetrievedChunk
from src.generation.answer_generator import (
    AnswerGenerator,
    coerce_ids,
    parse_bool,
    states_insufficient_evidence,
)
from src.generation.llm_client import (
    LLMClient,
    LLMError,
    MissingAPIKeyError,
    parse_json_object,
)
from src.generation.prompts import (
    ANSWER_SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    assemble_context,
    build_answer_prompt,
)


class FakeLLM(LLMClient):
    """Scripted LLM. Each response is raw text (parsed like a real client), an already
    parsed object (returned as-is), or an exception (raised).

    ``temperature``/``max_tokens`` default to None so tests can tell an omitted argument
    from one passed explicitly."""

    def __init__(self, responses: list, model: str = "fake-model") -> None:
        self.model = model
        self.responses = list(responses)
        self.calls: list[dict] = []

    def chat_json(self, system: str, user: str, temperature: float | None = None,
                  max_tokens: int | None = None) -> tuple[dict, str]:
        self.calls.append({"system": system, "user": user, "temperature": temperature,
                           "max_tokens": max_tokens})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, str):
            return parse_json_object(response), response
        return response, json.dumps(response)


def make_chunk(i: int, document_id: str = "doc_a", section: str | None = "Governing Law",
               text: str | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{document_id}_chunk_{i:04d}",
        document_id=document_id,
        display_name=f"{document_id.upper()} Agreement",
        chunk_index=i,
        section_title=section,
        text=text or f"Clause text number {i}.",
        start_char=i * 100,
        end_char=i * 100 + 50,
    )


def answer_json(answer: str, supported: object, ids: object) -> str:
    return json.dumps({"answer": answer, "supported": supported, "source_chunk_ids": ids})


@pytest.fixture
def chunks() -> list[RetrievedChunk]:
    return [make_chunk(0, "doc_a"), make_chunk(1, "doc_b"), make_chunk(2, "doc_a")]


# --------------------------------------------------------------------------- #
# parse_json_object
# --------------------------------------------------------------------------- #

def test_parse_plain_json():
    assert parse_json_object('{"a": 1}') == {"a": 1}


def test_parse_code_fenced_json_with_prose():
    text = 'Sure, here it is:\n```json\n{"answer": "x", "supported": true}\n```\nDone.'
    assert parse_json_object(text) == {"answer": "x", "supported": True}


def test_parse_skips_non_json_braces_and_handles_braces_in_strings():
    text = 'Note {not json} then {"answer": "uses {braces} and }", "n": {"k": [1, 2]}} tail'
    assert parse_json_object(text) == {"answer": "uses {braces} and }", "n": {"k": [1, 2]}}


def test_parse_skips_prose_brace_that_wraps_json():
    assert parse_json_object('Result {see: {"answer": "x"}}') == {"answer": "x"}


@pytest.mark.parametrize("text", [
    "", "   ", None, "no object here", '{"answer": "unclosed"',
    # a truncated outer object must not be replaced by a complete nested object
    '{"answer": "x", "meta": {"answer": "inner", "supported": true}, "supported": tr',
    # an invalid (but closed) outer object is skipped whole, including its nested object
    '{"answer": "x", "supported": True, "meta": {"answer": "inner"}}',
    # beyond Python's int digit limit (plain ValueError) / deep enough for RecursionError
    pytest.param('{"n": ' + "9" * 5000 + "}", id="int-digit-limit"),
    pytest.param('{"a": ' + "[" * 100_000, id="deep-nesting"),
])
def test_parse_failure_raises_llm_error_with_raw_text(text):
    with pytest.raises(LLMError) as info:
        parse_json_object(text)
    assert info.value.raw_text == (text or "")


def test_parse_truncated_object_reports_truncation():
    with pytest.raises(LLMError, match="truncated"):
        parse_json_object('```json\n{"answer": "x", "meta": {"k": 1}, "supported": tr')


def test_parse_skips_invalid_object_and_returns_later_object():
    text = '{"answer": \'single\', "meta": {"k": 1}}\n{"answer": "ok", "supported": false}'
    assert parse_json_object(text) == {"answer": "ok", "supported": False}


def test_missing_api_key_error_is_llm_error():
    assert issubclass(MissingAPIKeyError, LLMError)
    assert issubclass(LLMError, RuntimeError)


# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #

def test_assemble_context_format():
    chunk = make_chunk(3, "doc_a", section=None, text="Body text.")
    assert assemble_context([chunk]) == (
        "SOURCE 1\nchunk_id: doc_a_chunk_0003\ndocument: DOC_A Agreement (doc_a)\n"
        "section: N/A\n\nBody text."
    )


def test_assemble_context_numbers_sources_in_order(chunks):
    context = assemble_context(chunks)
    positions = [context.index(f"SOURCE {i}\nchunk_id: {c.chunk_id}")
                 for i, c in enumerate(chunks, start=1)]
    assert positions == sorted(positions)
    assert "section: Governing Law" in context


def test_answer_prompts_contain_ids_question_and_json(chunks):
    user = build_answer_prompt("Which law governs?", chunks)
    for chunk in chunks:
        assert chunk.chunk_id in user
        assert chunk.text in user
    assert "Which law governs?" in user
    assert "json" in user
    assert "json" in ANSWER_SYSTEM_PROMPT
    assert INSUFFICIENT_EVIDENCE_MESSAGE in ANSWER_SYSTEM_PROMPT
    for key in ("answer", "supported", "source_chunk_ids"):
        assert f'"{key}"' in ANSWER_SYSTEM_PROMPT
    assert "must cite at least one" in ANSWER_SYSTEM_PROMPT


# --------------------------------------------------------------------------- #
# AnswerGenerator
# --------------------------------------------------------------------------- #

def test_generator_signature_accepts_only_question_and_chunks():
    params = list(inspect.signature(AnswerGenerator.generate).parameters)
    assert params == ["self", "question", "chunks"]


def test_valid_answer(chunks):
    raw = answer_json("New York law governs.", True,
                      [chunks[1].chunk_id, chunks[2].chunk_id, chunks[0].chunk_id])
    llm = FakeLLM([raw], model="deepseek-test")
    result = AnswerGenerator(llm, max_context_chunks=5, temperature=0.3,
                             max_tokens=321).generate("Which law governs?", chunks)

    assert result.supported is True
    assert result.answer == "New York law governs."
    assert result.source_chunk_ids == [chunks[1].chunk_id, chunks[2].chunk_id,
                                       chunks[0].chunk_id]
    assert result.document_ids == ["doc_b", "doc_a"]  # first-seen order (not sorted), unique
    assert result.invalid_source_ids == []
    assert result.parse_error is None
    assert result.model == "deepseek-test"
    assert result.raw_response == raw
    assert result.latency_ms >= 0.0
    assert result.question == "Which law governs?"

    call = llm.calls[0]
    assert call["system"] == ANSWER_SYSTEM_PROMPT
    assert call["temperature"] == 0.3
    assert call["max_tokens"] == 321
    assert all(c.chunk_id in call["user"] for c in chunks)


def test_generator_passes_default_generation_settings(chunks):
    llm = FakeLLM([answer_json("Texas law.", True, [chunks[0].chunk_id])])
    AnswerGenerator(llm).generate("q", chunks)
    assert (llm.calls[0]["temperature"], llm.calls[0]["max_tokens"]) == (0.0, 800)


def test_invented_source_id_is_filtered(chunks):
    raw = answer_json("Delaware law.", True, [chunks[1].chunk_id, "doc_z_chunk_0009",
                                              chunks[1].chunk_id])
    result = AnswerGenerator(FakeLLM([raw])).generate("q", chunks)
    assert result.source_chunk_ids == [chunks[1].chunk_id]
    assert result.invalid_source_ids == ["doc_z_chunk_0009"]
    assert result.document_ids == ["doc_b"]
    assert result.supported is True
    assert result.parse_error is None


def assert_insufficient(result, parse_error: str | None = None) -> None:
    """Not supported: canonical message, no valid sources; parse_error contains the text."""
    assert result.supported is False
    assert result.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.source_chunk_ids == []
    assert result.document_ids == []
    if parse_error is None:
        assert result.parse_error is None
    else:
        assert result.parse_error is not None and parse_error in result.parse_error


def test_supported_false_with_empty_answer_uses_insufficient_message(chunks):
    result = AnswerGenerator(FakeLLM([answer_json("", "false", [])])).generate("q", chunks)
    assert_insufficient(result)


def test_supported_false_replaces_substantive_answer(chunks):
    """Spec 6: if supported is false the answer must say the context is insufficient."""
    raw = answer_json("New York law governs.", False, [chunks[0].chunk_id, "doc_z_chunk_0009"])
    result = AnswerGenerator(FakeLLM([raw])).generate("q", chunks)
    assert_insufficient(result)
    assert result.invalid_source_ids == ["doc_z_chunk_0009"]  # invented ids stay recorded
    assert result.raw_response == raw                          # model wording kept here


def test_supported_true_with_empty_answer_is_not_supported(chunks):
    raw = answer_json("  ", True, [chunks[0].chunk_id])
    result = AnswerGenerator(FakeLLM([raw])).generate("q", chunks)
    assert_insufficient(result, parse_error="supported=true")


@pytest.mark.parametrize("answer", [
    INSUFFICIENT_EVIDENCE_MESSAGE,
    "the answer cannot be determined from the retrieved context",
    INSUFFICIENT_EVIDENCE_MESSAGE + " Section 5 may be relevant.",
])
def test_supported_true_with_insufficient_answer_is_not_supported(chunks, answer):
    raw = answer_json(answer, True, [chunks[0].chunk_id])
    result = AnswerGenerator(FakeLLM([raw])).generate("q", chunks)
    assert_insufficient(result, parse_error="insufficient evidence")


@pytest.mark.parametrize("ids", [["doc_z_chunk_0001"], [], None])
def test_supported_true_without_valid_source_is_not_supported(chunks, ids):
    raw = answer_json("Delaware law.", True, ids)
    result = AnswerGenerator(FakeLLM([raw])).generate("q", chunks)
    assert_insufficient(result, parse_error="no valid source_chunk_ids")
    assert result.invalid_source_ids == (ids or [])


def test_supported_true_without_source_key_is_not_supported(chunks):
    llm = FakeLLM([{"answer": "Delaware law.", "supported": True}])
    assert_insufficient(AnswerGenerator(llm).generate("q", chunks),
                        parse_error="no valid source_chunk_ids")


def test_malformed_json_sets_parse_error(chunks):
    raw = 'The answer is {"answer": "New York", "supported": tru'
    result = AnswerGenerator(FakeLLM([raw])).generate("q", chunks)
    assert_insufficient(result, parse_error="LLMError")
    assert result.raw_response == raw


def test_missing_required_keys_is_parse_error(chunks):
    llm = FakeLLM([{"answer": "New York", "source_chunk_ids": [chunks[0].chunk_id]}])
    result = AnswerGenerator(llm).generate("q", chunks)
    assert_insufficient(result, parse_error="missing keys: ['supported']")


def test_non_dict_response_is_parse_error(chunks):
    result = AnswerGenerator(FakeLLM([["not", "a", "dict"]])).generate("q", chunks)
    assert_insufficient(result, parse_error="response is not a JSON object")


@pytest.mark.parametrize("response,message", [
    ({"answer": {"text": "NY"}, "supported": True, "source_chunk_ids": ["doc_a_chunk_0000"]},
     "'answer' must be a string"),
    ({"answer": None, "supported": False, "source_chunk_ids": []}, "'answer' must be a string"),
    ({"answer": "NY", "supported": "maybe", "source_chunk_ids": ["doc_a_chunk_0000"]},
     "'supported' must be a boolean"),
    ({"answer": "NY", "supported": 2, "source_chunk_ids": ["doc_a_chunk_0000"]},
     "'supported' must be a boolean"),
    ('{"answer": "NY", "supported": NaN, "source_chunk_ids": ["doc_a_chunk_0000"]}',
     "'supported' must be a boolean"),
])
def test_wrong_key_types_are_parse_errors(chunks, response, message):
    result = AnswerGenerator(FakeLLM([response])).generate("q", chunks)
    assert_insufficient(result, parse_error=message)


def test_supported_string_flag_is_accepted(chunks):
    raw = answer_json("Texas law.", "TRUE", chunks[0].chunk_id)
    result = AnswerGenerator(FakeLLM([raw])).generate("q", chunks)
    assert result.supported is True
    assert result.parse_error is None
    assert result.source_chunk_ids == [chunks[0].chunk_id]


def test_code_fenced_json_response(chunks):
    raw = "```json\n" + answer_json("Texas law.", True, [chunks[0].chunk_id]) + "\n```"
    result = AnswerGenerator(FakeLLM([raw])).generate("q", chunks)
    assert result.parse_error is None
    assert result.supported is True
    assert result.answer == "Texas law."
    assert result.source_chunk_ids == [chunks[0].chunk_id]


def test_context_truncated_to_max_chunks():
    many = [make_chunk(i, f"doc_{i}") for i in range(8)]
    raw = answer_json("x", True, [many[1].chunk_id, many[5].chunk_id])
    llm = FakeLLM([raw])
    generator = AnswerGenerator(llm, max_context_chunks=3)
    result = generator.generate("q", many)

    user = llm.calls[0]["user"]
    for chunk in many[:3]:
        assert chunk.chunk_id in user
    for chunk in many[3:]:
        assert chunk.chunk_id not in user
        assert chunk.text not in user
    assert "SOURCE 4" not in user
    # a chunk beyond the context window was never shown, so citing it is invalid
    assert result.source_chunk_ids == [many[1].chunk_id]
    assert result.invalid_source_ids == [many[5].chunk_id]
    assert generator.select_context(many) == many[:3]


def test_no_chunks_skips_llm_call():
    llm = FakeLLM([])
    result = AnswerGenerator(llm).generate("q", [])
    assert llm.calls == []
    assert_insufficient(result)
    assert result.model == "fake-model"


def test_llm_error_is_recorded(chunks):
    llm = FakeLLM([LLMError("rate limited after retries", raw_text="partial")])
    result = AnswerGenerator(llm).generate("q", chunks)
    assert_insufficient(result, parse_error="LLMError")
    assert result.parse_error == "LLMError: rate limited after retries"
    assert result.raw_response == "partial"


def test_missing_api_key_propagates(chunks):
    llm = FakeLLM([MissingAPIKeyError("DEEPSEEK_API_KEY is not set")])
    with pytest.raises(MissingAPIKeyError):
        AnswerGenerator(llm).generate("q", chunks)


def test_invalid_max_context_chunks():
    with pytest.raises(ValueError):
        AnswerGenerator(FakeLLM([]), max_context_chunks=0)


@pytest.mark.parametrize("value,expected", [
    (True, True), (False, False), ("true", True), (" Yes ", True), ("false", False),
    ("No", False), (1, True), (0, False), (1.0, True),
    ("maybe", None), ("", None), (2, None), (-1, None), (float("nan"), None),
    (float("inf"), None), (10**400, None), (None, None), ([True], None),
])
def test_parse_bool(value, expected):
    assert parse_bool(value) is expected


@pytest.mark.parametrize("answer,expected", [
    (INSUFFICIENT_EVIDENCE_MESSAGE, True),
    ('  "THE ANSWER CANNOT BE DETERMINED  FROM THE RETRIEVED CONTEXT"  ', True),
    (INSUFFICIENT_EVIDENCE_MESSAGE + " However, clause 4 mentions notice.", True),
    ("New York law governs.", False),
    ("The agreement cannot be assigned without consent.", False),
    ("", False),
])
def test_states_insufficient_evidence(answer, expected):
    assert states_insufficient_evidence(answer) is expected


@pytest.mark.parametrize("value,expected", [
    (None, []),
    ("a_chunk_0001, b_chunk_0002", ["a_chunk_0001", "b_chunk_0002"]),
    (["x", " x ", "", "y"], ["x", "y"]),
    ("", []),
    (7, ["7"]),
])
def test_coerce_ids(value, expected):
    assert coerce_ids(value) == expected

"""Offline tests for DeepSeekClient and CachedLLMClient (fake/mocked transports, no network)."""
from __future__ import annotations

import copy
import json
import threading
import traceback
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
import yaml
from openai.types.chat import ChatCompletion

from src.config import CONFIG_DIR
from src.data.schemas import RetrievedChunk
from src.evaluation.llm_judge import LLMJudge
from src.generation import deepseek_client as deepseek_module
from src.generation import llm_cache as cache_module
from src.generation.answer_generator import AnswerGenerator
from src.generation.deepseek_client import JSON_HINT, DeepSeekAccountError, DeepSeekClient
from src.generation.llm_cache import CachedLLMClient, cache_key
from src.generation.llm_client import LLMClient, LLMError, MissingAPIKeyError, parse_json_object

FAKE_KEY = "sk-unit-test-SECRET-0123456789abcdef"
MODEL = "deepseek-test-model"
BASE_URL = "https://api.deepseek.test"
SYSTEM = "You are an evaluator. Respond with a json object."
USER = "Question: who are the parties?"
GOOD = '{"answer": "Acme and Beta", "supported": true}'


# --------------------------------------------------------------------------- fakes
def completion(content: str | None, finish_reason: str = "stop", prompt_tokens: int = 100,
               completion_tokens: int = 20, hit: int = 60, miss: int = 40,
               fingerprint: str = "fp_test") -> ChatCompletion:
    """A real SDK ChatCompletion object carrying DeepSeek's extra usage fields."""
    return ChatCompletion.model_validate({
        "id": "cmpl-1", "object": "chat.completion", "created": 1, "model": "deepseek-served",
        "system_fingerprint": fingerprint,
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens,
                  "prompt_cache_hit_tokens": hit, "prompt_cache_miss_tokens": miss},
    })


def completion_json(content: str | None, finish_reason: str = "stop") -> dict:
    return completion(content, finish_reason).model_dump(mode="json")


class FakeCompletions:
    def __init__(self, outcomes: list) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeOpenAI:
    """Mimics ``openai.OpenAI().chat.completions.create``."""

    def __init__(self, outcomes: list) -> None:
        self.completions = FakeCompletions(outcomes)
        self.chat = SimpleNamespace(completions=self.completions)


def make_client(outcomes: list, **kwargs) -> tuple[DeepSeekClient, FakeCompletions]:
    fake = FakeOpenAI(outcomes)
    params = {"api_key": FAKE_KEY, "model": MODEL, "base_url": BASE_URL, "client": fake,
              "backoff_seconds": 0.0, **kwargs}
    return DeepSeekClient(**params), fake.completions


def status_error(status: int, message: str = "boom") -> openai.APIStatusError:
    request = httpx.Request("POST", f"{BASE_URL}/chat/completions",
                            headers={"Authorization": f"Bearer {FAKE_KEY}"})
    body = {"error": {"message": message, "type": "invalid_request_error"}}
    response = httpx.Response(status, request=request, json=body)
    cls = {400: openai.BadRequestError, 401: openai.AuthenticationError,
           403: openai.PermissionDeniedError, 422: openai.UnprocessableEntityError,
           429: openai.RateLimitError, 503: openai.InternalServerError,
           }.get(status, openai.APIStatusError)
    return cls(f"Error code: {status} - {body}", response=response, body=body)


def sdk_client(handler, max_retries: int = 0) -> openai.OpenAI:
    """A real openai SDK client whose HTTP layer is an in-process mock transport."""
    return openai.OpenAI(api_key=FAKE_KEY, base_url=BASE_URL, max_retries=max_retries,
                         http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def assert_no_key(exc: BaseException) -> None:
    text = "".join(traceback.format_exception(exc))
    assert FAKE_KEY not in text
    assert FAKE_KEY not in str(exc) and FAKE_KEY not in repr(exc)
    assert FAKE_KEY not in getattr(exc, "raw_text", "")


# --------------------------------------------------------------------------- request shape
def test_request_shape():
    client, calls = make_client([completion(GOOD)])
    parsed, raw = client.chat_json(SYSTEM, USER, temperature=0.0, max_tokens=321)

    assert parsed == {"answer": "Acme and Beta", "supported": True}
    assert raw == GOOD
    assert len(calls.calls) == 1
    request = calls.calls[0]
    assert request["model"] == MODEL
    assert request["response_format"] == {"type": "json_object"}
    assert request["extra_body"] == {"thinking": {"type": "disabled"}}
    assert request["temperature"] == 0.0
    assert request["max_tokens"] == 321
    assert request["messages"] == [{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": USER}]


def test_thinking_left_default_when_not_disabled():
    client, calls = make_client([completion(GOOD)], disable_thinking=False)
    client.chat_json(SYSTEM, USER)
    assert "extra_body" not in calls.calls[0]


def test_defaults_match_interface():
    client = DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL)
    assert (client.timeout, client.max_retries, client.disable_thinking,
            client.empty_response_retries) == (90, 5, True, 2)
    with pytest.raises(ValueError):
        DeepSeekClient(api_key=FAKE_KEY, model="", base_url=BASE_URL)


@pytest.mark.parametrize(("system", "user", "expected_user"), [
    ("Be precise.", "Who signed?", "Who signed?" + JSON_HINT),
    ("Answer as a json object.", "Who signed?", "Who signed?"),
    ("Be precise.", "Return the json object.", "Return the json object."),
])
def test_json_word_enforced(system, user, expected_user):
    client, calls = make_client([completion(GOOD)])
    client.chat_json(system, user)
    messages = calls.calls[0]["messages"]
    assert messages[0]["content"] == system
    assert messages[1]["content"] == expected_user


def test_builds_openai_client_lazily_from_settings(monkeypatch):
    built: list[dict] = []

    def factory(**kwargs):
        built.append(kwargs)
        return FakeOpenAI([completion(GOOD), completion(GOOD)])

    monkeypatch.setattr(deepseek_module.openai, "OpenAI", factory)
    client = DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL, timeout=12.5,
                            max_retries=3)
    assert built == []
    client.chat_json(SYSTEM, USER)
    client.chat_json(SYSTEM, USER)
    assert built == [{"api_key": FAKE_KEY, "base_url": BASE_URL, "max_retries": 3,
                      "timeout": 12.5}]


def test_from_config_uses_base_yaml_generation_keys():
    generation = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text())["generation"]
    client = DeepSeekClient.from_config({**generation, "api_key": FAKE_KEY})
    assert client.model == generation["model"]
    assert client.base_url == generation["base_url"]
    assert client.timeout == generation["timeout_seconds"]
    assert client.max_retries == generation["max_retries"]
    assert client.disable_thinking is generation["disable_thinking"]
    assert client.empty_response_retries == generation["empty_response_retries"]


# --------------------------------------------------------------------------- retries/failures
@pytest.mark.parametrize("empty", ["", None, "   \n\n  "])
def test_empty_content_retried_then_succeeds(empty):
    client, calls = make_client([completion(empty), completion(empty), completion(GOOD)])
    parsed, raw = client.chat_json(SYSTEM, USER)
    assert parsed["answer"] == "Acme and Beta" and raw == GOOD
    assert len(calls.calls) == 3
    assert calls.calls[0] == calls.calls[2]  # the identical request is re-sent


def test_empty_content_exhausts_retries():
    client, calls = make_client([completion("")] * 3)
    with pytest.raises(LLMError, match="no valid JSON"):
        client.chat_json(SYSTEM, USER)
    assert len(calls.calls) == 3


def test_invalid_json_retried_then_llm_error():
    client, calls = make_client([completion("not json at all")] * 3 + [completion(GOOD)])
    with pytest.raises(LLMError) as info:
        client.chat_json(SYSTEM, USER)
    assert len(calls.calls) == 3
    assert info.value.raw_text == "not json at all"
    assert type(info.value) is LLMError


def test_invalid_json_then_valid_succeeds():
    client, calls = make_client([completion('{"answer": "cut'), completion(GOOD)],
                                empty_response_retries=1)
    assert client.chat_json(SYSTEM, USER)[1] == GOOD
    assert len(calls.calls) == 2


def test_zero_retries_means_single_attempt():
    client, calls = make_client([completion(""), completion(GOOD)], empty_response_retries=0)
    with pytest.raises(LLMError):
        client.chat_json(SYSTEM, USER)
    assert len(calls.calls) == 1


def test_retry_backoff_is_exponential(monkeypatch):
    delays: list[float] = []
    monkeypatch.setattr(deepseek_module.time, "sleep", delays.append)
    client, _ = make_client([completion("")] * 3, backoff_seconds=0.5)
    with pytest.raises(LLMError):
        client.chat_json(SYSTEM, USER)
    assert delays == [0.5, 1.0]


def test_finish_reason_length_is_truncation_error_without_retry():
    partial = '{"answer": "The agreement is governed by'
    client, calls = make_client([completion(partial, finish_reason="length"),
                                 completion(GOOD)])
    with pytest.raises(LLMError, match="truncated JSON") as info:
        client.chat_json(SYSTEM, USER, max_tokens=10)
    assert info.value.raw_text == partial
    assert len(calls.calls) == 1


def test_finish_reason_length_even_if_parseable():
    client, _ = make_client([completion(GOOD, finish_reason="length")])
    with pytest.raises(LLMError, match="truncated"):
        client.chat_json(SYSTEM, USER)


@pytest.mark.parametrize(("status", "phrase", "account_error"), [
    (400, "bad request", False),
    (401, "authentication failed", True),
    (402, "insufficient DeepSeek balance", True),
    (403, "permission denied", True),
    (422, "invalid parameters", False),
])
def test_client_errors_raise_without_retry(status, phrase, account_error):
    client, calls = make_client([status_error(status), completion(GOOD)])
    with pytest.raises(LLMError, match=phrase) as info:
        client.chat_json(SYSTEM, USER)
    assert len(calls.calls) == 1
    # Account errors must pass through consumers that only re-raise MissingAPIKeyError.
    assert isinstance(info.value, MissingAPIKeyError) is account_error
    assert isinstance(info.value, DeepSeekAccountError) is account_error
    if account_error:
        assert info.value.status_code == status
    assert "not retried" in str(info.value)
    assert client.usage_totals["calls"] == 0


def test_other_status_errors_are_plain_llm_errors():
    client, _ = make_client([status_error(404, "Model Not Exist")])
    with pytest.raises(LLMError, match="HTTP 404") as info:
        client.chat_json(SYSTEM, USER)
    assert type(info.value) is LLMError


@pytest.mark.parametrize("status", [429, 503])
def test_sdk_final_retryable_errors_surface_as_llm_error(status):
    client, calls = make_client([status_error(status, "busy"), completion(GOOD)])
    with pytest.raises(LLMError, match=f"HTTP {status}"):
        client.chat_json(SYSTEM, USER)
    assert len(calls.calls) == 1  # no extra outer loop stacked on the SDK's retries


def test_timeout_and_connection_errors_surface_as_llm_error():
    request = httpx.Request("POST", f"{BASE_URL}/chat/completions")
    for exc, phrase in [(openai.APITimeoutError(request=request), "timed out"),
                        (openai.APIConnectionError(request=request), "could not connect")]:
        client, _ = make_client([exc])
        with pytest.raises(LLMError, match=phrase):
            client.chat_json(SYSTEM, USER)


@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_missing_key_raises_only_when_called(api_key):
    fake = FakeOpenAI([completion(GOOD)])
    client = DeepSeekClient(api_key=api_key, model=MODEL, base_url=BASE_URL, client=fake)
    with pytest.raises(MissingAPIKeyError):
        client.chat_json(SYSTEM, USER)
    assert fake.completions.calls == []


def test_missing_key_does_not_build_sdk_client(monkeypatch):
    def factory(**_):
        raise AssertionError("OpenAI client must not be built without a key")

    monkeypatch.setattr(deepseek_module.openai, "OpenAI", factory)
    client = DeepSeekClient(api_key=None, model=MODEL, base_url=BASE_URL)
    with pytest.raises(MissingAPIKeyError):
        client.chat_json(SYSTEM, USER)


# --------------------------------------------------------------------------- usage
def test_usage_capture_and_totals():
    client, _ = make_client([completion(GOOD), completion(""), completion(GOOD, hit=0, miss=5,
                                                                          prompt_tokens=5)])
    assert client.last_usage is None
    client.chat_json(SYSTEM, USER)
    usage = client.last_usage
    assert set(usage) == {"model", "system_fingerprint", "prompt_tokens", "completion_tokens",
                          "prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "latency_ms"}
    assert usage["model"] == "deepseek-served"
    assert usage["system_fingerprint"] == "fp_test"
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (100, 20)
    assert (usage["prompt_cache_hit_tokens"], usage["prompt_cache_miss_tokens"]) == (60, 40)
    assert usage["latency_ms"] >= 0

    client.chat_json(SYSTEM, USER)  # one empty attempt (billed) + one good attempt
    assert client.last_usage["prompt_cache_miss_tokens"] == 5
    totals = client.usage_totals
    assert totals["calls"] == 3
    assert totals["prompt_tokens"] == 205
    assert totals["completion_tokens"] == 60
    assert totals["prompt_cache_hit_tokens"] == 120
    assert totals["prompt_cache_miss_tokens"] == 85
    assert totals["latency_ms"] >= 0


def test_last_usage_reset_when_call_gets_no_response():
    client, _ = make_client([completion(GOOD), status_error(402)])
    client.chat_json(SYSTEM, USER)
    assert client.last_usage is not None
    with pytest.raises(LLMError):
        client.chat_json(SYSTEM, USER)
    assert client.last_usage is None
    assert client.usage_totals["calls"] == 1


def test_usage_tolerates_missing_usage_fields():
    response = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content=GOOD))])
    client, _ = make_client([response])
    client.chat_json(SYSTEM, USER)
    assert client.last_usage["model"] == MODEL
    assert client.last_usage["prompt_cache_hit_tokens"] is None
    assert client.usage_totals["calls"] == 1 and client.usage_totals["prompt_tokens"] == 0


# --------------------------------------------------------------------------- key hygiene
def test_key_never_in_repr_or_exceptions():
    client, _ = make_client([
        status_error(401, f"Authentication Fails, Your api key: {FAKE_KEY} is invalid"),
        status_error(400, f"bad header Bearer {FAKE_KEY}"),
        status_error(402, f"balance for {FAKE_KEY}"),
        status_error(503, f"overloaded {FAKE_KEY}"),
        openai.OpenAIError(f"weird failure with {FAKE_KEY}"),
    ])
    assert FAKE_KEY not in repr(client) and FAKE_KEY not in str(client)
    for _ in range(5):
        with pytest.raises(LLMError) as info:
            client.chat_json(SYSTEM, USER)
        assert_no_key(info.value)
        assert info.value.__cause__ is None and info.value.__suppress_context__

    missing = DeepSeekClient(api_key=None, model=MODEL, base_url=BASE_URL)
    with pytest.raises(MissingAPIKeyError) as info:
        missing.chat_json(SYSTEM, USER)
    assert_no_key(info.value)


def test_key_never_logged(caplog):
    client, _ = make_client([completion(""), completion("garbage"), completion(GOOD)])
    with caplog.at_level("DEBUG"):
        client.chat_json(SYSTEM, USER)
    assert "retry" in caplog.text
    assert FAKE_KEY not in caplog.text


# --------------------------------------------------------------------------- real SDK, mock HTTP
def test_real_sdk_http_body_and_headers():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=completion_json(GOOD))

    client = DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL,
                            client=sdk_client(handler))
    parsed, _ = client.chat_json("Plain system.", "Plain user.", temperature=0.0, max_tokens=50)
    assert parsed["supported"] is True
    assert len(seen) == 1
    assert seen[0].url.path.endswith("/chat/completions")
    assert seen[0].headers["authorization"] == f"Bearer {FAKE_KEY}"
    body = json.loads(seen[0].content)
    assert body["thinking"] == {"type": "disabled"}  # extra_body is merged into the JSON body
    assert body["response_format"] == {"type": "json_object"}
    assert body["model"] == MODEL and body["max_tokens"] == 50 and body["temperature"] == 0.0
    assert body["messages"][1]["content"] == "Plain user." + JSON_HINT
    assert client.last_usage["prompt_cache_hit_tokens"] == 60


def test_real_sdk_retries_5xx_itself_then_succeeds():
    responses = [httpx.Response(503, headers={"retry-after-ms": "1"},
                                json={"error": {"message": "busy"}}),
                 httpx.Response(200, json=completion_json(GOOD))]
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return responses.pop(0)

    client = DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL,
                            client=sdk_client(handler, max_retries=2))
    assert client.chat_json(SYSTEM, USER)[1] == GOOD
    assert len(seen) == 2
    assert client.usage_totals["calls"] == 1


def test_real_sdk_429_exhausted_surfaces_llm_error():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(429, headers={"retry-after-ms": "1"},
                              json={"error": {"message": "rate limited"}})

    client = DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL,
                            client=sdk_client(handler, max_retries=1))
    with pytest.raises(LLMError, match="HTTP 429"):
        client.chat_json(SYSTEM, USER)
    assert len(seen) == 2


@pytest.mark.parametrize(("status", "phrase"), [(402, "insufficient DeepSeek balance"),
                                                (401, "authentication failed")])
def test_real_sdk_does_not_retry_402_or_401(status, phrase):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json={"error": {"message": f"nope {FAKE_KEY}"}})

    client = DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL,
                            client=sdk_client(handler, max_retries=3))
    with pytest.raises(LLMError, match=phrase) as info:
        client.chat_json(SYSTEM, USER)
    assert len(seen) == 1
    assert_no_key(info.value)


def choice_body(content: object) -> dict:
    body = completion_json(GOOD)
    body["choices"][0]["message"]["content"] = content
    return body


JSON_TYPE = {"content-type": "application/json"}
# 200 responses the SDK does not turn into a ChatCompletion (or raises on while decoding).
OFF_SCHEMA_RESPONSES = {
    "blank_keepalive_body": lambda: httpx.Response(200, headers=JSON_TYPE, content=b"\n\n"),
    "empty_json_body": lambda: httpx.Response(200, headers=JSON_TYPE, content=b""),
    "truncated_json_body": lambda: httpx.Response(200, headers=JSON_TYPE,
                                                  content=b'{"id": "x", "choi'),
    "non_utf8_json_body": lambda: httpx.Response(200, headers=JSON_TYPE, content=b"\xff\xfe{"),
    "html_body": lambda: httpx.Response(200, headers={"content-type": "text/html"},
                                        content=b"<html>busy</html>"),
    "error_object_body": lambda: httpx.Response(200, json={"error": {"message": "overloaded"}}),
    "list_content": lambda: httpx.Response(200, json=choice_body([{"type": "text",
                                                                   "text": GOOD}])),
    "numeric_content": lambda: httpx.Response(200, json=choice_body(7)),
    "string_choices": lambda: httpx.Response(200, json={**completion_json(GOOD),
                                                        "choices": "abc"}),
}


@pytest.mark.parametrize("name", sorted(OFF_SCHEMA_RESPONSES))
def test_real_sdk_off_schema_200_is_retried_then_llm_error(name):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return OFF_SCHEMA_RESPONSES[name]()

    client = DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL,
                            client=sdk_client(handler), backoff_seconds=0.0)
    with pytest.raises(LLMError, match="no valid JSON object after 3 attempt") as info:
        client.chat_json(SYSTEM, USER)
    assert type(info.value) is LLMError
    assert len(seen) == 1 + client.empty_response_retries
    assert_no_key(info.value)


@pytest.mark.parametrize("name", ["blank_keepalive_body", "truncated_json_body", "html_body"])
def test_real_sdk_off_schema_200_then_valid_succeeds(name):
    responses = [OFF_SCHEMA_RESPONSES[name](), httpx.Response(200, json=completion_json(GOOD))]
    client = DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL,
                            client=sdk_client(lambda _: responses.pop(0)), backoff_seconds=0.0)
    assert client.chat_json(SYSTEM, USER) == (json.loads(GOOD), GOOD)
    assert client.last_usage["system_fingerprint"] == "fp_test"


def test_undecodable_body_reason_is_reported():
    client = DeepSeekClient(
        api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL, empty_response_retries=0,
        client=sdk_client(lambda _: OFF_SCHEMA_RESPONSES["blank_keepalive_body"]()))
    with pytest.raises(LLMError, match="undecodable response body") as info:
        client.chat_json(SYSTEM, USER)
    assert info.value.raw_text == ""
    assert client.last_usage is None and client.usage_totals["calls"] == 0


@pytest.mark.parametrize("response", [
    "plain text the SDK returns for a non-JSON content type",
    SimpleNamespace(error={"message": "overloaded"}),
    SimpleNamespace(choices=[SimpleNamespace(finish_reason=None,
                                             message=SimpleNamespace(content=["x"]))]),
])
def test_fake_off_schema_response_reads_as_empty(response):
    client, calls = make_client([response] * 3)
    with pytest.raises(LLMError, match="empty content"):
        client.chat_json(SYSTEM, USER)
    assert len(calls.calls) == 3


# --------------------------------------------------------------------------- consumers
CHUNK = RetrievedChunk(chunk_id="c1", document_id="d1", text="The term is five years.",
                       start_char=0, end_char=23)


def sdk_deepseek(handler) -> DeepSeekClient:
    return DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL,
                          client=sdk_client(handler), backoff_seconds=0.0)


@pytest.mark.parametrize("status", [401, 402, 403])
def test_account_errors_stop_generator_and_judge(status, tmp_path):
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": f"denied {FAKE_KEY}"}})

    for llm in (sdk_deepseek(handler), CachedLLMClient(sdk_deepseek(handler), tmp_path)):
        with pytest.raises(DeepSeekAccountError) as info:
            AnswerGenerator(llm).generate("What is the term?", [CHUNK])
        assert info.value.status_code == status
        assert_no_key(info.value)
        with pytest.raises(DeepSeekAccountError):
            LLMJudge(llm).correctness("What is the term?", ["five years"], "five years")
        with pytest.raises(DeepSeekAccountError):
            LLMJudge(llm).faithfulness("What is the term?", "five years", [CHUNK])
    assert cache_files(tmp_path) == []


def test_undecodable_body_is_a_per_query_failure_for_consumers():
    llm = sdk_deepseek(lambda _: OFF_SCHEMA_RESPONSES["blank_keepalive_body"]())
    answer = AnswerGenerator(llm).generate("What is the term?", [CHUNK])
    assert answer.supported is False and "undecodable" in answer.parse_error
    verdict = LLMJudge(llm).correctness("What is the term?", ["five years"], "five years")
    assert verdict["correctness"] is None and "undecodable" in verdict["error"]


# =========================================================================== CachedLLMClient
class CountingLLM(LLMClient):
    """Scripted inner client that records calls; exceptions in the script are raised."""

    def __init__(self, responses: list | None = None, model: str = MODEL,
                 with_usage: bool = True) -> None:
        self.model = model
        self.responses = list(responses or [])
        self.calls: list[tuple] = []
        if with_usage:
            self.last_usage: dict | None = None
            self.usage_totals = {"calls": 0}

    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]:
        self.calls.append((system, user, temperature, max_tokens))
        response = self.responses.pop(0) if self.responses else GOOD
        if isinstance(response, BaseException):
            raise response
        if hasattr(self, "usage_totals"):
            self.usage_totals["calls"] += 1
            self.last_usage = {"model": self.model, "completion_tokens": len(self.calls)}
        return json.loads(response), response


def cache_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def test_cache_miss_then_hit(tmp_path):
    inner = CountingLLM()
    cached = CachedLLMClient(inner, tmp_path / "cache")
    first = cached.chat_json(SYSTEM, USER, temperature=0.0, max_tokens=400)
    second = cached.chat_json(SYSTEM, USER, temperature=0.0, max_tokens=400)

    assert first == second == (json.loads(GOOD), GOOD)
    assert len(inner.calls) == 1
    assert inner.calls[0] == (SYSTEM, USER, 0.0, 400)
    assert (cached.hits, cached.misses) == (1, 1)
    assert cached.stats == {"hits": 1, "misses": 1}
    assert cached.model == MODEL


@pytest.mark.parametrize("change", [
    {"system": SYSTEM + " Be strict."},
    {"user": USER + "?"},
    {"temperature": 0.7},
    {"max_tokens": 401},
])
def test_cache_key_sensitivity(tmp_path, change):
    inner = CountingLLM()
    cached = CachedLLMClient(inner, tmp_path)
    base = {"system": SYSTEM, "user": USER, "temperature": 0.0, "max_tokens": 400}
    cached.chat_json(**base)
    cached.chat_json(**{**base, **change})
    assert len(inner.calls) == 2
    assert cached.misses == 2 and cached.hits == 0
    assert len(cache_files(tmp_path)) == 2


def test_cache_key_sensitive_to_model(tmp_path):
    CachedLLMClient(CountingLLM(model="model-a"), tmp_path).chat_json(SYSTEM, USER)
    other = CountingLLM(model="model-b")
    cached_b = CachedLLMClient(other, tmp_path)
    cached_b.chat_json(SYSTEM, USER)
    assert len(other.calls) == 1 and cached_b.misses == 1
    assert cache_key("model-a", SYSTEM, USER, 0.0, 800) != cache_key("model-b", SYSTEM, USER,
                                                                      0.0, 800)


def test_cache_key_numeric_normalisation():
    assert cache_key(MODEL, SYSTEM, USER, 0, 800) == cache_key(MODEL, SYSTEM, USER, 0.0, 800)
    assert len(cache_key(MODEL, SYSTEM, USER, 0.0, 800)) == 64


def test_failures_are_not_cached(tmp_path):
    inner = CountingLLM([LLMError("empty response", raw_text=""), GOOD])
    cached = CachedLLMClient(inner, tmp_path)
    with pytest.raises(LLMError):
        cached.chat_json(SYSTEM, USER)
    assert cache_files(tmp_path) == []
    assert cached.chat_json(SYSTEM, USER)[1] == GOOD
    assert len(inner.calls) == 2
    assert cached.misses == 2 and cached.hits == 0


def test_missing_key_error_propagates_uncached(tmp_path):
    client = DeepSeekClient(api_key=None, model=MODEL, base_url=BASE_URL)
    cached = CachedLLMClient(client, tmp_path)
    with pytest.raises(MissingAPIKeyError):
        cached.chat_json(SYSTEM, USER)
    assert cache_files(tmp_path) == []


def test_persistence_across_instances_sharded_and_atomic(tmp_path):
    writer_inner = CountingLLM()
    CachedLLMClient(writer_inner, tmp_path).chat_json(SYSTEM, USER, max_tokens=300)

    key = cache_key(MODEL, SYSTEM, USER, 0.0, 300)
    files = cache_files(tmp_path)
    assert files == [tmp_path / key[:2] / f"{key}.json"]  # no leftover temp files
    entry = json.loads(files[0].read_text(encoding="utf-8"))
    assert entry["parsed"] == json.loads(GOOD) and entry["raw"] == GOOD
    assert entry["model"] == MODEL and entry["usage"] == {"model": MODEL,
                                                          "completion_tokens": 1}

    reader_inner = CountingLLM([LLMError("must not be called")])
    reader = CachedLLMClient(reader_inner, tmp_path)
    assert reader.chat_json(SYSTEM, USER, max_tokens=300) == (json.loads(GOOD), GOOD)
    assert reader_inner.calls == [] and reader.hits == 1


def test_cache_hit_needs_no_api_key(tmp_path):
    CachedLLMClient(make_client([completion(GOOD)])[0], tmp_path).chat_json(SYSTEM, USER)
    offline = CachedLLMClient(DeepSeekClient(api_key=None, model=MODEL, base_url=BASE_URL),
                              tmp_path)
    assert offline.chat_json(SYSTEM, USER)[1] == GOOD


def test_refresh_bypasses_and_overwrites(tmp_path):
    CachedLLMClient(CountingLLM(), tmp_path).chat_json(SYSTEM, USER)
    newer = '{"answer": "Gamma", "supported": true}'
    inner = CountingLLM([newer])
    refreshing = CachedLLMClient(inner, tmp_path, refresh=True)
    assert refreshing.chat_json(SYSTEM, USER)[1] == newer
    assert len(inner.calls) == 1 and refreshing.misses == 1
    assert CachedLLMClient(CountingLLM(), tmp_path).chat_json(SYSTEM, USER)[1] == newer


@pytest.mark.parametrize("content", [
    "{not json",
    '{"parsed": "x", "raw": "x"}',  # parsed is not an object
    '{"parsed": {"a": 1}, "raw": 3}',  # raw is not a string
    '{"raw": "x"}',
    "[]",
])
def test_corrupt_entry_is_a_miss_and_rewritten(tmp_path, content):
    key = cache_key(MODEL, SYSTEM, USER, 0.0, 800)
    path = tmp_path / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    inner = CountingLLM()
    cached = CachedLLMClient(inner, tmp_path)
    assert cached.chat_json(SYSTEM, USER)[1] == GOOD
    assert len(inner.calls) == 1 and cached.misses == 1
    assert json.loads(path.read_text(encoding="utf-8"))["raw"] == GOOD


def test_failed_write_leaves_no_partial_file_and_returns_result(tmp_path, monkeypatch):
    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(cache_module.os, "replace", broken_replace)
    inner = CountingLLM()
    cached = CachedLLMClient(inner, tmp_path)
    assert cached.chat_json(SYSTEM, USER)[1] == GOOD
    assert cache_files(tmp_path) == []


def test_usage_forwarding(tmp_path):
    inner = CountingLLM()
    cached = CachedLLMClient(inner, tmp_path)
    assert cached.last_usage is None
    cached.chat_json(SYSTEM, USER)
    assert cached.last_usage == inner.last_usage is not None
    assert cached.last_from_cache is False
    cached.chat_json(SYSTEM, USER)
    assert cached.last_from_cache is True and cached.last_usage is None
    assert cached.usage_totals == {"calls": 1}

    bare = CachedLLMClient(CountingLLM(with_usage=False), tmp_path / "bare")
    bare.chat_json(SYSTEM, USER)
    assert bare.last_usage is None and bare.usage_totals is None


def test_provenance_on_miss_and_hit(tmp_path):
    client, _ = make_client([completion(GOOD, fingerprint="fp_first")])
    writer = CachedLLMClient(client, tmp_path)
    assert writer.last_provenance is None
    writer.chat_json(SYSTEM, USER)
    miss = writer.last_provenance
    assert miss["from_cache"] is False and miss["usage"]["system_fingerprint"] == "fp_first"
    assert miss["key"] == writer.key_for(SYSTEM, USER) and miss["created_at"]

    offline = CachedLLMClient(DeepSeekClient(api_key=None, model=MODEL, base_url=BASE_URL),
                              tmp_path)
    offline.chat_json(SYSTEM, USER)
    hit = offline.last_provenance
    assert offline.last_from_cache is True and offline.last_usage is None  # nothing billed
    assert hit["from_cache"] is True
    assert hit["usage"]["model"] == "deepseek-served"
    assert hit["usage"]["system_fingerprint"] == "fp_first"
    assert (hit["key"], hit["created_at"]) == (miss["key"], miss["created_at"])


def test_provenance_cleared_when_call_fails(tmp_path):
    cached = CachedLLMClient(CountingLLM([GOOD, LLMError("boom")]), tmp_path)
    cached.chat_json(SYSTEM, USER)
    assert cached.last_provenance is not None
    with pytest.raises(LLMError):
        cached.chat_json(SYSTEM, USER + " other")
    assert cached.last_provenance is None and cached.last_from_cache is False


def test_stored_usage_that_is_not_an_object_reads_as_none(tmp_path):
    key = cache_key(MODEL, SYSTEM, USER, 0.0, 800)
    path = tmp_path / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"parsed": {"a": 1}, "raw": '{"a": 1}', "usage": "x"}))
    cached = CachedLLMClient(CountingLLM([LLMError("must not be called")]), tmp_path)
    assert cached.chat_json(SYSTEM, USER) == ({"a": 1}, '{"a": 1}')
    assert cached.last_provenance["usage"] is None


def test_cache_key_includes_inner_identity(tmp_path):
    thinking_off, calls_off = make_client([completion(GOOD)])
    thinking_on, calls_on = make_client([completion('{"answer": "x", "supported": false}')],
                                        disable_thinking=False)
    CachedLLMClient(thinking_off, tmp_path).chat_json(SYSTEM, USER)
    cached_on = CachedLLMClient(thinking_on, tmp_path)
    assert cached_on.chat_json(SYSTEM, USER)[0]["answer"] == "x"
    assert len(calls_off.calls) == len(calls_on.calls) == 1 and cached_on.misses == 1
    assert len(cache_files(tmp_path)) == 2
    entry = json.loads(cached_on.path_for(cached_on.key_for(SYSTEM, USER)).read_text())
    assert entry["identity"] == {"disable_thinking": False}
    assert cache_key(MODEL, SYSTEM, USER, 0.0, 800, {"disable_thinking": True}) != cache_key(
        MODEL, SYSTEM, USER, 0.0, 800, {"disable_thinking": False})
    # clients without an identity keep the plain key
    assert CachedLLMClient(CountingLLM(), tmp_path).key_for(SYSTEM, USER) == cache_key(
        MODEL, SYSTEM, USER, 0.0, 800)


def test_lone_surrogate_response_is_cached(tmp_path, caplog):
    raw = '{"answer": "clause \\ud83d text", "supported": true}'

    class SurrogateLLM(CountingLLM):
        def chat_json(self, system, user, temperature=0.0, max_tokens=800):
            self.calls.append((system, user, temperature, max_tokens))
            return parse_json_object(raw), raw

    inner = SurrogateLLM()
    cached = CachedLLMClient(inner, tmp_path)
    first = cached.chat_json(SYSTEM, USER)
    assert first[0]["answer"] == "clause \ud83d text"
    with caplog.at_level("WARNING"):
        assert cached.chat_json(SYSTEM, USER) == first
    assert len(inner.calls) == 1 and cached.hits == 1
    assert "could not write" not in caplog.text
    assert cache_files(tmp_path)[0].read_bytes().isascii()


def test_lone_surrogate_in_prompt_has_a_key(tmp_path):
    cached = CachedLLMClient(CountingLLM(), tmp_path)
    cached.chat_json(SYSTEM, "section \ud83d text")
    assert cached.chat_json(SYSTEM, "section \ud83d text")[1] == GOOD and cached.hits == 1


def has_answer(parsed: dict) -> bool:
    return isinstance(parsed.get("answer"), str)


def test_validation_failure_is_returned_but_not_cached(tmp_path):
    inner = CountingLLM(['{"correctness": "N/A"}', GOOD])
    cached = CachedLLMClient(inner, tmp_path, validate=has_answer)
    assert cached.chat_json(SYSTEM, USER) == ({"correctness": "N/A"}, '{"correctness": "N/A"}')
    assert cache_files(tmp_path) == []
    assert cached.last_provenance["from_cache"] is False
    assert cached.chat_json(SYSTEM, USER)[1] == GOOD
    assert cached.chat_json(SYSTEM, USER)[1] == GOOD
    assert len(inner.calls) == 2 and (cached.misses, cached.hits) == (2, 1)


def test_stored_entry_failing_validation_is_a_miss(tmp_path):
    CachedLLMClient(CountingLLM(["{}"]), tmp_path).chat_json(SYSTEM, USER)  # no validator
    assert len(cache_files(tmp_path)) == 1
    inner = CountingLLM([GOOD])
    cached = CachedLLMClient(inner, tmp_path, validate=has_answer)
    assert cached.chat_json(SYSTEM, USER)[1] == GOOD
    assert len(inner.calls) == 1 and cached.misses == 1
    assert CachedLLMClient(CountingLLM([LLMError("no")]), tmp_path).chat_json(
        SYSTEM, USER)[1] == GOOD  # the bad entry was overwritten


def test_invalidate_evicts_one_entry(tmp_path):
    newer = '{"answer": "Gamma", "supported": true}'
    inner = CountingLLM(["{}", GOOD, newer])
    cached = CachedLLMClient(inner, tmp_path)
    cached.chat_json(SYSTEM, USER, max_tokens=400)
    cached.chat_json(SYSTEM, USER + " other", max_tokens=400)
    assert cached.invalidate(SYSTEM, USER, max_tokens=400) is True
    assert cached.invalidate(SYSTEM, USER, max_tokens=400) is False
    assert cached.chat_json(SYSTEM, USER, max_tokens=400)[1] == newer
    assert cached.chat_json(SYSTEM, USER + " other", max_tokens=400)[1] == GOOD
    assert len(inner.calls) == 3 and cached.hits == 1


class EchoCompletions:
    """Answers each request by its user message tag; usage and fingerprint depend on it."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        tag = kwargs["messages"][1]["content"].split()[-1]
        return completion(json.dumps({"q": tag}), prompt_tokens=1000 if tag == "A" else 1,
                          fingerprint=f"fp_{tag}")


def test_concurrent_calls_keep_their_own_usage(tmp_path, monkeypatch):
    """Thread A is paused after its response arrived while thread B completes a call."""
    a_parsing, b_done = threading.Event(), threading.Event()
    real_parse = deepseek_module.parse_json_object

    def gated_parse(text: str) -> dict:
        if '"A"' in text:
            a_parsing.set()
            assert b_done.wait(10)
        return real_parse(text)

    monkeypatch.setattr(deepseek_module, "parse_json_object", gated_parse)
    inner = DeepSeekClient(api_key=FAKE_KEY, model=MODEL, base_url=BASE_URL,
                           client=EchoCompletions())
    cached = CachedLLMClient(inner, tmp_path)
    seen: dict[str, tuple] = {}
    errors: list[BaseException] = []

    def run(tag: str) -> None:
        try:
            cached.chat_json(SYSTEM, f"question {tag}")
            seen[tag] = (inner.last_usage, cached.last_usage, cached.last_provenance)
        except BaseException as exc:  # surfaced in the main thread
            errors.append(exc)

    thread_a = threading.Thread(target=run, args=("A",))
    thread_b = threading.Thread(target=run, args=("B",))
    thread_a.start()
    assert a_parsing.wait(10)
    try:
        thread_b.start()
        thread_b.join(10)
    finally:
        b_done.set()
    thread_a.join(10)
    assert not errors and set(seen) == {"A", "B"}

    for tag, tokens in (("A", 1000), ("B", 1)):
        inner_usage, cached_usage, provenance = seen[tag]
        assert inner_usage == cached_usage == provenance["usage"]
        assert (inner_usage["system_fingerprint"], inner_usage["prompt_tokens"]) == (
            f"fp_{tag}", tokens)
        entry = json.loads(cached.path_for(cached.key_for(SYSTEM, f"question {tag}"))
                           .read_text(encoding="utf-8"))
        assert entry["parsed"] == {"q": tag}
        assert entry["usage"]["system_fingerprint"] == f"fp_{tag}"
        assert entry["usage"]["prompt_tokens"] == tokens
    assert inner.last_usage is None and cached.last_provenance is None  # main thread made none
    assert inner.usage_totals["calls"] == 2 and inner.usage_totals["prompt_tokens"] == 1001


def test_cached_deepseek_end_to_end(tmp_path):
    client, calls = make_client([completion(GOOD)])
    cached = CachedLLMClient(client, tmp_path)
    assert cached.chat_json(SYSTEM, USER) == cached.chat_json(SYSTEM, USER)
    assert len(calls.calls) == 1
    assert cached.usage_totals["calls"] == 1
    assert FAKE_KEY not in repr(cached)
    assert all(FAKE_KEY not in p.read_text(encoding="utf-8") for p in cache_files(tmp_path))

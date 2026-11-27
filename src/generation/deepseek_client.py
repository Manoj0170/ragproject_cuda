"""DeepSeek chat client (OpenAI-compatible API) that returns one JSON object per call.

Behaviour follows docs/RESEARCH.md section 5 (live-verified 2026-09-13):
- thinking mode is ON by default and silently ignores ``temperature``, so it is disabled
  with ``extra_body={"thinking": {"type": "disabled"}}``;
- JSON mode requires the word "json" in the prompt; content can come back empty, so empty
  or unparseable content (or an undecodable 200 body) gets a small outer retry;
- ``finish_reason == "length"`` means truncated JSON and is a failure;
- 400/401/402/403/422 are never retried; the openai SDK retries 408/409/429/5xx itself
  (``max_retries``), and whatever it finally raises surfaces as LLMError.

Every failure of ``chat_json`` is an LLMError. Account-level failures (401/402/403) raise
DeepSeekAccountError, a MissingAPIKeyError subclass, so consumers that pass
MissingAPIKeyError through (AnswerGenerator, LLMJudge) stop the run instead of recording
every later query as a per-query failure. The API key is never put into messages, reprs,
or logs.
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from typing import Any

import openai

from src.generation.llm_client import (
    LLMClient,
    LLMError,
    MissingAPIKeyError,
    parse_json_object,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

JSON_HINT = "\nRespond in json."
USAGE_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens",
                      "prompt_cache_miss_tokens")
# Client-side errors: retrying the identical request cannot succeed.
_NON_RETRYABLE = {
    400: "DeepSeek rejected the request as malformed (HTTP 400 bad request)",
    401: "DeepSeek authentication failed (HTTP 401): check DEEPSEEK_API_KEY",
    402: "insufficient DeepSeek balance (HTTP 402): top up the account",
    403: "DeepSeek denied access (HTTP 403 permission denied): check the account",
    422: "DeepSeek rejected the request parameters (HTTP 422 invalid parameters)",
}
# Failures of the account, not of one request: every later call would fail the same way.
ACCOUNT_ERROR_STATUSES = frozenset({401, 402, 403})
_MAX_DETAIL_CHARS = 300


class DeepSeekAccountError(MissingAPIKeyError):
    """The key or account cannot be used (HTTP 401/402/403); fatal for a whole run.

    Subclasses MissingAPIKeyError so existing consumers re-raise it. ``status_code`` is the
    HTTP status.
    """

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class DeepSeekClient(LLMClient):
    """JSON-mode chat completions against DeepSeek with usage accounting.

    ``last_usage`` is per thread: the last decodable HTTP response of this thread's most
    recent call (None if that call got none). ``usage_totals`` accumulates every decodable
    response from all threads, including empty/invalid attempts that were retried (those are
    billed too). A missing API key raises MissingAPIKeyError on the first ``chat_json`` call,
    not at construction. ``client`` injects an OpenAI-like object (tests);
    ``backoff_seconds`` is the base delay of the empty/invalid-content retry.
    """

    def __init__(self, api_key: str | None, model: str, base_url: str, timeout: float = 90,
                 max_retries: int = 5, disable_thinking: bool = True,
                 empty_response_retries: int = 2, client: Any | None = None, *,
                 backoff_seconds: float = 1.0) -> None:
        if not model:
            raise ValueError("model must be provided (from configs, never hardcoded)")
        if empty_response_retries < 0:
            raise ValueError("empty_response_retries must be >= 0")
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.disable_thinking = disable_thinking
        self.empty_response_retries = empty_response_retries
        self.backoff_seconds = backoff_seconds
        self._api_key = (api_key or "").strip() or None
        self._client = client
        self._lock = threading.Lock()
        self._local = threading.local()
        self.usage_totals: dict[str, int | float] = {
            "calls": 0, **dict.fromkeys(USAGE_TOKEN_FIELDS, 0), "latency_ms": 0.0,
        }

    @classmethod
    def from_config(cls, generation_cfg: Mapping[str, Any],
                    client: Any | None = None) -> DeepSeekClient:
        """Build from the ``generation`` section of ``load_config()``."""
        return cls(
            api_key=generation_cfg.get("api_key"),
            model=generation_cfg["model"],
            base_url=generation_cfg["base_url"],
            timeout=generation_cfg.get("timeout_seconds", 90),
            max_retries=generation_cfg.get("max_retries", 5),
            disable_thinking=generation_cfg.get("disable_thinking", True),
            empty_response_retries=generation_cfg.get("empty_response_retries", 2),
            client=client,
        )

    @property
    def last_usage(self) -> dict[str, Any] | None:
        return getattr(self._local, "usage", None)

    @property
    def cache_identity(self) -> dict[str, Any]:
        """Settings besides ``model`` that change outputs; CachedLLMClient adds them to keys."""
        return {"disable_thinking": self.disable_thinking}

    def __repr__(self) -> str:
        return (f"DeepSeekClient(model={self.model!r}, base_url={self.base_url!r}, "
                f"disable_thinking={self.disable_thinking}, "
                f"api_key_set={self._api_key is not None})")

    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]:
        """Return ``(parsed_json_object, raw_text)``; raise LLMError on failure."""
        self._local.usage = None  # never report a previous call's usage for this one
        client = self._get_client()
        request = self._build_request(system, user, temperature, max_tokens)
        attempts = self.empty_response_retries + 1
        raw, reason = "", ""
        for attempt in range(attempts):
            if attempt:
                delay = self.backoff_seconds * 2 ** (attempt - 1)
                logger.warning("DeepSeek %s; retry %d/%d in %.1fs", reason, attempt,
                               self.empty_response_retries, delay)
                time.sleep(delay)
            response = self._create(client, request)
            raw, finish_reason = _content(response)
            if finish_reason == "length":
                raise LLMError(f"truncated JSON: finish_reason='length' at "
                               f"max_tokens={max_tokens}", raw_text=raw)
            if not raw.strip():
                reason = ("returned an undecodable response body" if response is None else
                          f"returned empty content (finish_reason={finish_reason!r})")
                continue
            try:
                return parse_json_object(raw), raw
            except LLMError as exc:
                reason = f"returned unusable content: {exc}"
        raise LLMError(f"DeepSeek gave no valid JSON object after {attempts} attempt(s); "
                       f"last response {reason}", raw_text=raw)

    def _get_client(self) -> Any:
        if self._api_key is None:
            raise MissingAPIKeyError("DEEPSEEK_API_KEY is not set (environment or .env)")
        if self._client is None:
            self._client = openai.OpenAI(api_key=self._api_key, base_url=self.base_url,
                                         max_retries=self.max_retries, timeout=self.timeout)
        return self._client

    def _build_request(self, system: str, user: str, temperature: float,
                       max_tokens: int) -> dict[str, Any]:
        if "json" not in system and "json" not in user:
            user += JSON_HINT  # JSON mode without the word "json" can emit only whitespace
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.disable_thinking:
            request["extra_body"] = {"thinking": {"type": "disabled"}}
        return request

    def _create(self, client: Any, request: dict[str, Any]) -> Any | None:
        """One chat completion (SDK retries included), with errors mapped to LLMError.

        Returns None when a response arrived but its body could not be decoded (the SDK does
        not wrap that: e.g. a blank or cut-off ``application/json`` body). Exceptions are
        raised ``from None``: the SDK exception holds the request headers.
        """
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(**request)
        except openai.APIStatusError as exc:
            raise self._status_error(exc) from None
        except openai.APITimeoutError:
            raise LLMError(f"DeepSeek request timed out (timeout={self.timeout}s) after "
                           "SDK retries") from None
        except openai.APIConnectionError:
            raise LLMError(f"could not connect to DeepSeek at {self.base_url} after SDK "
                           "retries") from None
        except openai.OpenAIError as exc:
            detail = self._redact(f"{type(exc).__name__}: {exc}")[:_MAX_DETAIL_CHARS]
            raise LLMError(f"DeepSeek client error: {detail}") from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        self._record_usage(response, (time.perf_counter() - start) * 1000.0)
        return response

    def _status_error(self, exc: openai.APIStatusError) -> LLMError:
        status = exc.status_code
        if status == 401:  # auth error bodies may echo key fragments: omit the detail
            message = f"{_NON_RETRYABLE[401]} [not retried]"
        else:
            detail = self._redact(str(exc.message))[:_MAX_DETAIL_CHARS]
            message = (f"{_NON_RETRYABLE[status]} [not retried]. Server said: {detail}"
                       if status in _NON_RETRYABLE else
                       f"DeepSeek API error (HTTP {status}) after SDK retries. "
                       f"Server said: {detail}")
        if status in ACCOUNT_ERROR_STATUSES:
            return DeepSeekAccountError(message, status_code=status)
        return LLMError(message)

    def _redact(self, text: str) -> str:
        return text.replace(self._api_key, "***") if self._api_key else text

    def _record_usage(self, response: Any, latency_ms: float) -> None:
        usage = getattr(response, "usage", None)
        record: dict[str, Any] = {
            "model": _as_str(getattr(response, "model", None)) or self.model,
            "system_fingerprint": _as_str(getattr(response, "system_fingerprint", None)),
            **{field: _as_int(getattr(usage, field, None)) for field in USAGE_TOKEN_FIELDS},
            "latency_ms": round(latency_ms, 1),
        }
        self._local.usage = record
        with self._lock:
            self.usage_totals["calls"] += 1
            for field in USAGE_TOKEN_FIELDS:
                self.usage_totals[field] += record[field] or 0
            self.usage_totals["latency_ms"] += latency_ms


def _content(response: Any) -> tuple[str, str | None]:
    """``(message content or "", finish_reason)`` of the first choice.

    Anything off-schema (no response, a text body the SDK returned as ``str``, a 200
    ``{"error": ...}`` body, non-string content) reads as empty content.
    """
    choices = getattr(response, "choices", None)
    if not isinstance(choices, (list, tuple)) or not choices:
        return "", None
    content = getattr(getattr(choices[0], "message", None), "content", None)
    return _as_str(content) or "", _as_str(getattr(choices[0], "finish_reason", None))


def _as_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None

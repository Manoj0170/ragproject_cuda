"""On-disk response cache for any LLMClient.

DeepSeek has no ``seed`` parameter (docs/RESEARCH.md section 5), so generation and judge
outputs are cached to make evaluation re-runs reproducible and free. Each successful
response is one JSON file at ``cache_dir/<key[:2]>/<key>.json``, written atomically (temp
file + ``os.replace``) as pure ASCII. The key is the sha256 of (model, system, user,
temperature, max_tokens) plus the inner client's ``cache_identity`` (other settings that
change outputs, e.g. DeepSeek's ``disable_thinking``). Inner-client errors are never cached,
and neither are responses rejected by the optional ``validate`` callable.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.generation.llm_client import LLMClient
from src.utils.hashing import sha256_text
from src.utils.logging import get_logger

logger = get_logger(__name__)


def cache_key(model: str, system: str, user: str, temperature: float, max_tokens: int,
              identity: Mapping[str, Any] | None = None) -> str:
    """sha256 over the request fields; ``0`` and ``0.0`` temperatures share a key.

    ``identity`` (JSON-serialisable) is included only when non-empty, so clients without one
    keep the plain key.
    """
    fields: dict[str, Any] = {"model": model, "system": system, "user": user,
                              "temperature": float(temperature), "max_tokens": int(max_tokens)}
    if identity:
        fields["identity"] = dict(identity)
    return sha256_text(json.dumps(fields, sort_keys=True))  # ASCII: lone surrogates hash too


class CachedLLMClient(LLMClient):
    """Wraps an LLMClient; identical requests are answered from disk without calling it.

    ``refresh=True`` skips lookups (always calls the inner client) and overwrites entries.
    ``validate(parsed) -> bool`` (must not raise) rejects schema-invalid responses: they are
    returned but not written, and a stored entry that fails it is a miss. ``hits``/``misses``
    count lookups. Per thread: ``last_from_cache``; ``last_usage`` is the inner client's
    usage after a real call and None after a hit (billed usage only); ``last_provenance`` is
    ``{"from_cache", "key", "created_at", "usage"}`` of the served entry on hits AND misses
    (None if the call failed). ``usage_totals`` is forwarded (real calls only).
    """

    def __init__(self, inner: LLMClient, cache_dir: str | Path, refresh: bool = False,
                 validate: Callable[[dict], bool] | None = None) -> None:
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.refresh = refresh
        self.validate = validate
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        self._local = threading.local()

    @property
    def model(self) -> str:
        return self.inner.model

    @property
    def last_from_cache(self) -> bool:
        return getattr(self._local, "from_cache", False)

    @property
    def last_provenance(self) -> dict[str, Any] | None:
        return getattr(self._local, "provenance", None)

    @property
    def last_usage(self) -> dict[str, Any] | None:
        return None if self.last_from_cache else getattr(self.inner, "last_usage", None)

    @property
    def usage_totals(self) -> dict[str, Any] | None:
        return getattr(self.inner, "usage_totals", None)

    @property
    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses}

    def __repr__(self) -> str:
        return f"CachedLLMClient(inner={self.inner!r}, cache_dir={str(self.cache_dir)!r})"

    def path_for(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    @property
    def identity(self) -> dict[str, Any] | None:
        """The inner client's ``cache_identity`` (None when it has no mapping one)."""
        identity = getattr(self.inner, "cache_identity", None)
        return dict(identity) if isinstance(identity, Mapping) and identity else None

    def key_for(self, system: str, user: str, temperature: float = 0.0,
                max_tokens: int = 800) -> str:
        """The cache key of a request made through this wrapper."""
        return cache_key(self.model, system, user, temperature, max_tokens, self.identity)

    def invalidate(self, system: str, user: str, temperature: float = 0.0,
                   max_tokens: int = 800) -> bool:
        """Delete one request's entry; True if an entry existed."""
        try:
            self.path_for(self.key_for(system, user, temperature, max_tokens)).unlink()
        except FileNotFoundError:
            return False
        return True

    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]:
        """Cached ``(parsed_json_object, raw_text)``; inner errors propagate uncached."""
        self._local.provenance = None
        key = self.key_for(system, user, temperature, max_tokens)
        path = self.path_for(key)
        entry = None if self.refresh else self._lookup(path)
        self._local.from_cache = entry is not None
        with self._lock:
            if entry is None:
                self.misses += 1
            else:
                self.hits += 1
        if entry is None:
            parsed, raw = self.inner.chat_json(system, user, temperature=temperature,
                                               max_tokens=max_tokens)
            entry = {
                "key": key, "model": self.model, "identity": self.identity,
                "temperature": float(temperature), "max_tokens": int(max_tokens),
                "parsed": parsed, "raw": raw, "usage": getattr(self.inner, "last_usage", None),
                "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            if self._valid(parsed):
                _write_atomic(path, entry)
            else:
                logger.warning("not caching LLM response that failed validation: %s", path)
        self._local.provenance = {
            "from_cache": self.last_from_cache, "key": key,
            "created_at": entry.get("created_at"), "usage": entry.get("usage"),
        }
        return entry["parsed"], entry["raw"]

    def _valid(self, parsed: dict) -> bool:
        return self.validate is None or bool(self.validate(parsed))

    def _lookup(self, path: Path) -> dict[str, Any] | None:
        entry = _read_entry(path)
        if entry is not None and not self._valid(entry["parsed"]):
            logger.warning("ignoring LLM cache entry that fails validation: %s", path)
            return None
        return entry


def _read_entry(path: Path) -> dict[str, Any] | None:
    """The cached entry or None when absent or unusable (treated as a miss).

    A returned entry has a dict ``parsed``, a str ``raw``, and ``usage`` as a dict or None.
    """
    try:
        with open(path, encoding="utf-8") as f:
            entry = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        logger.warning("ignoring unreadable LLM cache entry %s: %s", path, exc)
        return None
    if (not isinstance(entry, dict) or not isinstance(entry.get("parsed"), dict)
            or not isinstance(entry.get("raw"), str)):
        logger.warning("ignoring malformed LLM cache entry %s", path)
        return None
    if not isinstance(entry.get("usage"), dict):
        entry["usage"] = None
    return entry


def _write_atomic(path: Path, entry: dict[str, Any]) -> None:
    """Write via a temp file in the same directory + ``os.replace``.

    A failed write is logged, not raised: the (already paid-for) response is still returned.
    """
    tmp: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(entry, f)  # ASCII output: lone surrogates (from \u escapes) round-trip
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as exc:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)
        logger.warning("could not write LLM cache entry %s: %s", path, exc)

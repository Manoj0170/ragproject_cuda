"""Qdrant client factory (spec section 4)."""
from __future__ import annotations

from qdrant_client import QdrantClient

MEMORY_URL = ":memory:"
LOCAL_PREFIXES = ("local:", "path:")


def get_client(url: str | None, api_key: str | None = None,
               path: str | None = None) -> QdrantClient:
    """Create a Qdrant client.

    ``url == ":memory:"`` -> in-process client (tests); ``url`` starting with ``local:`` or
    ``path:`` (or explicit ``path``) -> local on-disk client; else a server client at ``url``.
    ``api_key`` is sent only when non-blank.
    """
    if url == MEMORY_URL:
        return QdrantClient(MEMORY_URL)
    if url and url.startswith(LOCAL_PREFIXES):
        return QdrantClient(path=url.split(":", 1)[1])
    if path:
        return QdrantClient(path=path)
    if not url:
        raise ValueError("get_client needs a Qdrant url, ':memory:', or a local path")
    key = api_key.strip() if api_key else ""
    return QdrantClient(url=url, api_key=key or None)

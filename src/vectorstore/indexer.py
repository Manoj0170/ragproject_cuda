"""Embed chunks with BGE-M3 and upsert them into Qdrant (spec section 4).

Leakage rules (spec section 0): the embedded text is the raw chunk text, optionally
prefixed by a header built ONLY from the contract display name and the chunker-detected
section title; the payload is ``Chunk.payload()`` and must stay within
``ALLOWED_PAYLOAD_KEYS``. Nothing annotation-derived is accepted here.
"""
from __future__ import annotations

import time
import uuid
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient, models
from tqdm import tqdm

from src.data.schemas import ALLOWED_PAYLOAD_KEYS, Chunk, RetrievedChunk
from src.embeddings.types import EmbeddingOutput, SparseVector
from src.utils.logging import get_logger

logger = get_logger(__name__)

Vectors = tuple[np.ndarray, SparseVector]


class PassageEmbedder(Protocol):
    def encode_passages(self, texts: list[str]) -> EmbeddingOutput: ...


class VectorCache(Protocol):
    """The EmbeddingCache interface used here (key = hash of model name + embedded text)."""

    def key(self, text: str) -> str: ...

    def get_many(self, keys: list[str]) -> dict[str, Vectors]: ...

    def put_many(self, items: dict[str, Vectors]) -> None: ...


def point_id(chunk_id: str) -> str:
    """Deterministic Qdrant point id (UUID) for a chunk id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def embedded_text(chunk: Chunk | RetrievedChunk, contextual_header: bool) -> str:
    """Text sent to the embedder (and reranker); the header uses only display_name and
    section_title."""
    if not contextual_header:
        return chunk.text
    section = chunk.section_title or "N/A"
    return f"Contract: {chunk.display_name}\nSection: {section}\n\n{chunk.text}"


def checked_payload(chunk: Chunk) -> dict:
    """``chunk.payload()``; raises ValueError if it holds any non-whitelisted key."""
    payload = chunk.payload()
    extra = set(payload) - ALLOWED_PAYLOAD_KEYS
    if extra:
        raise ValueError(f"payload keys not allowed in Qdrant (leakage guard): {sorted(extra)}")
    return payload


def index_chunks(client: QdrantClient, collection: str, chunks: list[Chunk],
                 embedder: PassageEmbedder, cache: VectorCache | None,
                 contextual_header: bool, batch_size: int = 64, dense_name: str = "dense",
                 sparse_name: str = "sparse", show_progress: bool = True) -> dict:
    """Embed (or load cached vectors for) ``chunks`` and upsert one point per chunk.

    Works batch by batch: cache lookup, embed the missing texts, store them in the cache,
    upsert with ``wait=True``. Re-indexing the same chunks overwrites the same point ids.
    A point whose sparse vector is empty gets only the dense vector.

    Returns ``{indexed, cached, embedded, empty_sparse, seconds}`` where ``cached`` counts
    chunks whose vectors came from the cache and ``embedded`` those encoded in this call.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("chunk ids passed to index_chunks must be unique")
    payloads = [checked_payload(chunk) for chunk in chunks]

    started = time.perf_counter()
    stats = {"indexed": 0, "cached": 0, "embedded": 0, "empty_sparse": 0}
    with tqdm(total=len(chunks), desc=f"index {collection}", unit="chunk",
              disable=not show_progress) as progress:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            texts = [embedded_text(chunk, contextual_header) for chunk in batch]
            vectors, n_cached = _vectors_for(texts, embedder, cache)
            points = []
            for chunk, payload, (dense, sparse) in zip(batch, payloads[start:start + batch_size],
                                                       vectors, strict=True):
                vector: dict = {dense_name: np.asarray(dense, dtype=np.float32).tolist()}
                if sparse.is_empty():
                    stats["empty_sparse"] += 1
                else:
                    vector[sparse_name] = models.SparseVector(indices=list(sparse.indices),
                                                              values=list(sparse.values))
                points.append(models.PointStruct(id=point_id(chunk.chunk_id), vector=vector,
                                                 payload=payload))
            client.upsert(collection_name=collection, points=points, wait=True)
            stats["indexed"] += len(batch)
            stats["cached"] += n_cached
            stats["embedded"] += len(batch) - n_cached
            progress.update(len(batch))
    result = {**stats, "seconds": round(time.perf_counter() - started, 3)}
    logger.info("indexed %s into %s: %s", len(chunks), collection, result)
    return result


def _vectors_for(texts: list[str], embedder: PassageEmbedder,
                 cache: VectorCache | None) -> tuple[list[Vectors], int]:
    """Vectors for ``texts`` (input order) and how many came from the cache.

    Identical texts are embedded once; newly embedded vectors are written to the cache.
    """
    if cache is None:
        keys, found = list(texts), {}
    else:
        keys = [cache.key(text) for text in texts]
        found = cache.get_many(list(dict.fromkeys(keys)))
    n_cached = sum(key in found for key in keys)

    missing = {key: text for key, text in zip(keys, texts, strict=True) if key not in found}
    if missing:
        output = embedder.encode_passages(list(missing.values()))
        if len(output) != len(missing):
            raise ValueError(f"embedder returned {len(output)} vectors for {len(missing)} texts")
        new = {key: (output.dense[i], output.sparse[i]) for i, key in enumerate(missing)}
        if cache is not None:
            cache.put_many(new)
        found = {**found, **new}
    return [found[key] for key in keys], n_cached

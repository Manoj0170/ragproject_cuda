"""Helpers for BGE-M3 learned sparse (lexical) vectors."""
from __future__ import annotations

from qdrant_client import models

from src.embeddings.types import SparseVector

__all__ = ["SparseVector", "lexical_score", "prune", "to_qdrant"]


def lexical_score(q: SparseVector, d: SparseVector) -> float:
    """BGE-M3 lexical matching score: plain dot product over shared token ids."""
    if len(q.indices) > len(d.indices):
        q, d = d, q
    doc = d.as_dict()
    return float(sum(w * doc[i] for i, w in zip(q.indices, q.values, strict=True)
                     if i in doc))


def to_qdrant(v: SparseVector) -> models.SparseVector:
    """Convert to a Qdrant sparse vector with python int indices and float values."""
    return models.SparseVector(indices=[int(i) for i in v.indices],
                               values=[float(w) for w in v.values])


def prune(v: SparseVector, top_k: int | None = None, min_weight: float = 0.0) -> SparseVector:
    """Keep weights strictly above ``min_weight``, then at most the ``top_k`` largest.

    Ties in weight are broken by the smaller token id; kept entries preserve input order.
    """
    if top_k is not None and top_k < 0:
        raise ValueError("top_k must be >= 0 or None")
    pairs = enumerate(zip(v.indices, v.values, strict=True))
    kept = [(pos, i, w) for pos, (i, w) in pairs if w > min_weight]
    if top_k is not None and len(kept) > top_k:
        kept = sorted(kept, key=lambda item: (-item[2], item[1]))[:top_k]
        kept.sort()
    return SparseVector([i for _, i, _ in kept], [w for _, _, w in kept])

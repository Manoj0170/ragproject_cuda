"""Weighted Reciprocal Rank Fusion (spec section 5).

Fusion looks only at the rank positions produced by the retrieval legs; it never sees
annotations, relevance labels, or gold chunk ids.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction

from src.data.schemas import RetrievedChunk

# Legs whose per-leg score and rank are carried onto the fused chunk.
_LEG_FIELDS: dict[str, tuple[str, str]] = {
    "dense": ("dense_score", "dense_rank"),
    "sparse": ("sparse_score", "sparse_rank"),
}


def _exact(value: float, name: str) -> Fraction:
    """Exact rational of ``value``'s shortest decimal form (0.3 -> 3/10); finite and >= 0."""
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return Fraction(str(number))


def reciprocal_rank_fusion(ranked_lists: Mapping[str, Sequence[RetrievedChunk]], k: int = 60,
                           weights: Mapping[str, float] | None = None,
                           top_k: int | None = None) -> list[RetrievedChunk]:
    """Fuse ranked lists with ``score(d) = sum_r w_r / (k + rank_r(d))``.

    * ``rank_r(d)`` is the 1-based position of ``d`` in leg ``r``; if a chunk id repeats
      within one leg only its first occurrence counts. Legs absent from ``weights`` get 1.0.
      ``k`` and every weight must be finite and >= 0.
    * Order: fused score desc, then best individual rank asc, then ``chunk_id`` asc. Scores
      are computed as exact rationals, reading ``k`` and weights at their shortest decimal
      form (a weight of 0.3 is exactly 3/10). Mathematically equal scores therefore tie
      exactly, whatever the leg order or weight values, and the tie-break always applies.
      ``rrf_score`` stores the correctly rounded float of the exact score.
    * For the ``dense``/``sparse`` legs present in ``ranked_lists``, the leg's score (from the
      input chunk) and rank (its position in that leg) are copied onto the fused chunk, or set
      to None when the chunk is absent from that leg. Other leg names are fused but not carried.
    * ``rrf_score``/``rrf_rank`` are set on copies; input chunks and lists are never mutated.
    """
    exact_k = _exact(k, "k")
    if top_k is not None and top_k < 0:
        raise ValueError(f"top_k must be >= 0 or None, got {top_k}")
    exact_weights = {leg: _exact(w, f"RRF weight for leg {leg!r}")
                     for leg, w in (weights or {}).items()}

    first_seen: dict[str, RetrievedChunk] = {}
    scores: dict[str, Fraction] = {}
    best_rank: dict[str, int] = {}
    leg_hits: dict[str, dict[str, tuple[int, RetrievedChunk]]] = {}
    for leg, chunks in ranked_lists.items():
        weight = exact_weights.get(leg, Fraction(1))
        hits = leg_hits[leg] = {}
        for rank, chunk in enumerate(chunks, start=1):
            cid = chunk.chunk_id
            if cid in hits:
                continue
            hits[cid] = (rank, chunk)
            first_seen.setdefault(cid, chunk)
            scores[cid] = scores.get(cid, Fraction(0)) + weight / (exact_k + rank)
            best_rank[cid] = min(rank, best_rank.get(cid, rank))

    order = sorted(scores, key=lambda cid: (-scores[cid], best_rank[cid], cid))
    if top_k is not None:
        order = order[:top_k]

    fused: list[RetrievedChunk] = []
    for position, cid in enumerate(order, start=1):
        update: dict[str, float | int | None] = {"rrf_score": float(scores[cid]),
                                                 "rrf_rank": position}
        for leg, (score_field, rank_field) in _LEG_FIELDS.items():
            if leg not in leg_hits:
                continue
            hit = leg_hits[leg].get(cid)
            update[score_field] = getattr(hit[1], score_field) if hit else None
            update[rank_field] = hit[0] if hit else None
        fused.append(first_seen[cid].model_copy(update=update, deep=True))
    return fused

"""Per-query retrieval metrics and their aggregation (spec section 7, plan sections 24-28).

Every function scores ONE query from its final ranked list, after retrieval is complete.

Conventions:
* ``retrieved_ids`` is ranked best-first. A chunk id that repeats counts only at its first
  occurrence; later positions are not shifted (so they stay aligned with document ids).
* ``k`` must be >= 1. A list shorter than ``k`` is scored as if padded with non-relevant
  items (precision@k always divides by ``k``).
* Empty relevant set: the query cannot be scored for chunk relevance. Every relevance metric
  returns 0.0 for it, and ``aggregate`` excludes it from the ``GOLD_METRICS`` means (it is
  counted in ``n_without_relevant``).
"""
from __future__ import annotations

import math
import numbers
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def _hit_positions(retrieved_ids: Sequence[str], relevant_ids: Iterable[str],
                   k: int | None) -> list[int]:
    """1-based positions (within top-k, or the whole list if k is None) of first occurrences
    of relevant ids."""
    relevant = set(relevant_ids)
    seen: set[str] = set()
    positions: list[int] = []
    for position, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant and cid not in seen:
            seen.add(cid)
            positions.append(position)
    return positions


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    """Query-level hit (plan section 24): 1.0 if ANY relevant chunk is in the top-k, else 0.0."""
    _check_k(k)
    return 1.0 if _hit_positions(retrieved_ids, relevant_ids, k) else 0.0


def chunk_recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Collection[str],
                      k: int) -> float:
    """|top-k ∩ relevant| / |relevant|; 0.0 when there are no relevant chunks."""
    _check_k(k)
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(_hit_positions(retrieved_ids, relevant, k)) / len(relevant)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: Collection[str],
                   k: int) -> float:
    """|top-k ∩ relevant| / k."""
    _check_k(k)
    return len(_hit_positions(retrieved_ids, relevant_ids, k)) / k


def span_hit_at_k(retrieved_ids: Sequence[str], span_containing_ids: Collection[str],
                  k: int) -> float:
    """Plan section 25: 1.0 if a chunk that fully contains a gold span is in the top-k.

    A query whose spans are all split across chunks has no containing chunk and scores 0.0.
    """
    return recall_at_k(retrieved_ids, span_containing_ids, k)


def document_hit_at_k(retrieved_doc_ids: Sequence[str], gold_document_id: str | None,
                      k: int) -> float:
    """Plan section 26: 1.0 if any of the top-k retrieved chunks belongs to the gold document.

    ``retrieved_doc_ids`` is aligned with the chunk ranking (one entry per chunk, repeats
    expected).
    """
    _check_k(k)
    return 1.0 if gold_document_id and gold_document_id in retrieved_doc_ids[:k] else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Collection[str]) -> float:
    """Plan section 27: 1 / rank of the first relevant chunk in the list; 0.0 if none."""
    positions = _hit_positions(retrieved_ids, relevant_ids, None)
    return 1.0 / positions[0] if positions else 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: Collection[str], k: int) -> float:
    """Plan section 28: binary-relevance nDCG@k.

    DCG = sum over relevant hits at position i of 1 / log2(i + 1); the ideal DCG places
    ``min(|relevant|, k)`` relevant chunks at the top. 0.0 when there are no relevant chunks.
    """
    _check_k(k)
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    dcg = math.fsum(1.0 / math.log2(p + 1) for p in _hit_positions(retrieved_ids, relevant, k))
    idcg = math.fsum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg


def compute_query_metrics(retrieved_ids: Sequence[str], retrieved_doc_ids: Sequence[str],
                          relevant_ids: Collection[str], span_containing_ids: Collection[str],
                          gold_document_id: str | None,
                          ks: Iterable[int]) -> dict[str, float]:
    """All per-query metrics under the key names ``aggregate`` recognises.

    Keys: ``recall@k``, ``chunk_recall@k``, ``precision@k``, ``span_hit@k``,
    ``document_hit@k``, ``ndcg@k`` for each k, plus ``mrr`` (reciprocal rank over the list).
    """
    out: dict[str, float] = {}
    for k in ks:
        out[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
        out[f"chunk_recall@{k}"] = chunk_recall_at_k(retrieved_ids, relevant_ids, k)
        out[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_ids, k)
        out[f"span_hit@{k}"] = span_hit_at_k(retrieved_ids, span_containing_ids, k)
        out[f"document_hit@{k}"] = document_hit_at_k(retrieved_doc_ids, gold_document_id, k)
        out[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant_ids, k)
    out["mrr"] = reciprocal_rank(retrieved_ids, relevant_ids)
    return out


# Metric names recognised by ``aggregate``. A record key names a metric after lower-casing and
# dropping any cutoff suffix: ``nDCG@5``, ``ndcg_at_5`` and ``ndcg`` all name ``ndcg``.

#: Metrics that need gold annotations, averaged only over queries with >= 1 relevant chunk.
#: An unanswerable query has no reference and scores a meaningless 0.0 on them (retrieval
#: metrics here; exact match, token F1 and semantic similarity in ``generation_metrics``).
GOLD_METRICS: frozenset[str] = frozenset({
    "recall", "hit", "hit_rate", "chunk_recall", "precision", "span_hit", "ndcg", "mrr",
    "reciprocal_rank", "em", "exact_match", "f1", "token_f1", "semantic_similarity",
})
#: LLM-judge scores; a field may hold the ``LLMJudge`` output dict instead of the bare score.
JUDGE_METRICS: frozenset[str] = frozenset({
    "correctness", "faithfulness", "judge_correctness", "judge_faithfulness",
})
#: Metrics averaged over all queries (the judge also rates abstentions on unanswerable ones).
ALL_QUERY_METRICS: frozenset[str] = frozenset({"document_hit"}) | JUDGE_METRICS
#: Numeric per-query fields that are not metrics and are never averaged.
NON_METRIC_FIELDS: frozenset[str] = frozenset({"alignment_errors"})

_KNOWN_METRICS = GOLD_METRICS | ALL_QUERY_METRICS
_CUTOFF_SUFFIX = re.compile(r"(?:@|_at_)\d+$")


def _metric_name(key: object) -> str:
    return _CUTOFF_SUFFIX.sub("", str(key).lower())


def _metric_value(key: str, name: str, value: Any) -> float | None:
    """A known metric's value: unwraps a judge output dict, rejects non-numeric values."""
    if name in JUDGE_METRICS and isinstance(value, Mapping):
        value = value.get(name.removeprefix("judge_"))
    if value is None or isinstance(value, numbers.Real):
        return value
    raise TypeError(f"metric {key!r} must be a number or None, got {type(value).__name__}")


def aggregate(per_query: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Mean of each metric across queries, plus counts.

    Each record must contain ``relevant_chunk_ids``. Metrics are top-level record fields,
    named as described above ``GOLD_METRICS``; output keys keep the record's spelling.

    * ``GOLD_METRICS`` are averaged over queries with at least one relevant chunk only.
    * ``ALL_QUERY_METRICS`` are averaged over all queries.
    * Any other real-valued, non-bool field not in ``NON_METRIC_FIELDS`` is also averaged over
      all queries and reported in a logged warning, so a misnamed metric is never dropped.
      Remaining fields (ids, text, lists, bool flags, dicts such as ``latency_ms``) are ignored.
    * None values are skipped; a metric with no eligible values is reported as None.

    Raises ``TypeError`` if a known metric holds a non-numeric value, and ``ValueError`` if a
    field nests known metrics (e.g. ``{"judge": {"correctness": ...}}``); flatten them.
    Returns ``{metric: mean | None, ..., "n", "n_with_relevant", "n_without_relevant"}``.
    """
    values: dict[str, list[float]] = {}
    unrecognised: set[str] = set()
    n_with_relevant = 0
    for record in per_query:
        has_relevant = bool(record["relevant_chunk_ids"])
        n_with_relevant += has_relevant
        for key, value in record.items():
            name = _metric_name(key)
            if name in _KNOWN_METRICS:
                value = _metric_value(key, name, value)
                eligible = has_relevant or name in ALL_QUERY_METRICS
            elif (isinstance(value, numbers.Real) and not isinstance(value, bool)
                  and name not in NON_METRIC_FIELDS):
                unrecognised.add(key)
                eligible = True
            elif isinstance(value, Mapping) and any(_metric_name(s) in _KNOWN_METRICS
                                                    for s in value):
                raise ValueError(f"field {key!r} nests metrics; put them at the record's top level")
            else:
                continue
            bucket = values.setdefault(key, [])
            if eligible and value is not None:
                bucket.append(float(value))
    if unrecognised:
        logger.warning("aggregate: unrecognised numeric fields averaged over all queries: %s",
                       sorted(unrecognised))
    out: dict[str, Any] = {
        key: (math.fsum(vals) / len(vals) if vals else None) for key, vals in values.items()
    }
    out["n"] = len(per_query)
    out["n_with_relevant"] = n_with_relevant
    out["n_without_relevant"] = len(per_query) - n_with_relevant
    return out

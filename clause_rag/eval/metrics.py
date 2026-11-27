"""Retrieval and generation metrics.

All retrieval metrics are computed DETERMINISTICALLY against CUAD's
lawyer-annotated gold chunks (no LLM judge). Generation metrics are likewise
deterministic: faithfulness is measured as verifiable grounding (exact-quote
containment + citation validity + correct refusal), and answer correctness via
SQuAD-style token F1 against the gold answer span.
"""
import math
import re
from collections import Counter
from collections.abc import Sequence

# --------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------- #


def context_recall(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    """Fraction of gold chunks that appear in the top-k retrieved."""
    if not gold:
        return 0.0
    topk = set(retrieved[:k])
    return len(topk & gold) / len(gold)


def context_precision(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    """Fraction of the top-k retrieved chunks that are gold."""
    topk = retrieved[:k]
    if not topk:
        return 0.0
    return sum(1 for c in topk if c in gold) / len(topk)


def context_precision_rank_aware(retrieved: Sequence[str], gold: set[str],
                                 k: int) -> float:
    """RAGAS-style rank-aware context precision (average precision @k).

    Rewards placing gold chunks at the TOP of the list, not merely inside it.
    """
    if not gold:
        return 0.0
    topk = retrieved[:k]
    hits = 0
    total = 0.0
    for i, cid in enumerate(topk, start=1):
        if cid in gold:
            hits += 1
            total += hits / i
    denom = min(len(gold), k)
    return total / denom if denom else 0.0


def hit_at_k(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    return 1.0 if any(c in gold for c in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], gold: set[str]) -> float:
    for i, cid in enumerate(retrieved, start=1):
        if cid in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: set[str], k: int) -> float:
    """Binary-relevance nDCG@k."""
    if not gold:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 1)
              for i, cid in enumerate(retrieved[:k], start=1) if cid in gold)
    ideal_n = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg else 0.0


# --------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------- #

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def token_f1(prediction: str, gold: str) -> float:
    """SQuAD-style token-overlap F1 between predicted and gold answer text."""
    p, g = _tokens(prediction), _tokens(gold)
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def answer_recall(prediction: str, gold: str) -> float:
    """How much of the gold answer's tokens the prediction covers."""
    p, g = _tokens(prediction), _tokens(gold)
    if not g:
        return 0.0
    common = Counter(p) & Counter(g)
    return sum(common.values()) / len(g)


def span_containment(prediction: str, gold_spans: Sequence[str],
                     threshold: float = 0.6) -> float:
    """Did the answer capture a gold span?

    Fairer than token-F1 for extractive contract QA: a correct short answer
    ("the State of Delaware") should not be penalised against a long gold span.
    Scores 1.0 if any gold span is substantially covered by the prediction
    (normalised substring match, or >= `threshold` of the span's tokens present).
    """
    if not gold_spans:
        return 0.0
    pred_norm = " ".join(_tokens(prediction))
    if not pred_norm:
        return 0.0
    pred_set = Counter(_tokens(prediction))
    for span in gold_spans:
        span_toks = _tokens(span)
        if not span_toks:
            continue
        span_norm = " ".join(span_toks)
        # Either direction of containment counts as a hit.
        if span_norm in pred_norm or pred_norm in span_norm:
            return 1.0
        covered = sum((pred_set & Counter(span_toks)).values()) / len(span_toks)
        if covered >= threshold:
            return 1.0
    return 0.0


def precision_ceiling(gold: set[str], k: int) -> float:
    """Max attainable context precision@k given only |gold| relevant chunks.

    With ~2 gold chunks, precision@10 can never exceed 0.2 - reporting raw
    precision@10 without this context is misleading.
    """
    if k <= 0:
        return 0.0
    return min(len(gold), k) / k


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0

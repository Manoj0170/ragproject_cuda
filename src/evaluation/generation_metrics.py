"""Deterministic answer metrics (spec section 7).

Exact match and token F1 follow the official SQuAD v1.1 evaluation script;
``cuad_jaccard_match`` follows the official CUAD ``evaluate.py`` matching rule; semantic
similarity is the max cosine between embedding vectors. Gold answers are evaluation-side
data and are only ever compared against an already generated prediction.

Empty inputs: a blank prediction, or no non-blank gold answers, scores 0.0 on every metric
(no reference to compare against; unanswerable items are judged via ``supported`` instead).
``retrieval_metrics.aggregate`` therefore averages these metrics over answerable queries only.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable
from typing import Any, Protocol

import numpy as np

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = frozenset(string.punctuation)
#: Official CUAD evaluate.py: a prediction matches a gold answer at word-set Jaccard >= 0.5.
CUAD_JACCARD_THRESHOLD = 0.5
_CUAD_REMOVED = str.maketrans("", "", ".,;:")


class PassageEncoder(Protocol):
    """Embedder whose ``encode_passages`` result has ``.dense`` of shape (n, dim)."""

    def encode_passages(self, texts: list[str]) -> Any: ...


def normalize_answer(s: str) -> str:
    """SQuAD normalisation: lowercase, drop punctuation, drop articles, collapse whitespace."""
    text = "".join(ch for ch in s.lower() if ch not in _PUNCTUATION)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def _usable_golds(pred: str, golds: str | Iterable[str]) -> list[str]:
    """Non-blank gold answers, or [] when the prediction itself is blank.

    A single string is treated as one gold answer, not as a sequence of characters.
    """
    if not pred or not pred.strip():
        return []
    items = [golds] if isinstance(golds, str) else list(golds)
    return [g for g in items if g and g.strip()]


def exact_match(pred: str, golds: str | Iterable[str]) -> float:
    """1.0 if the normalised prediction equals any normalised gold answer, else 0.0."""
    usable = _usable_golds(pred, golds)
    if not usable:
        return 0.0
    normalized = normalize_answer(pred)
    return 1.0 if any(normalized == normalize_answer(g) for g in usable) else 0.0


def _f1(pred_tokens: list[str], gold_tokens: list[str]) -> float:
    overlap = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(pred: str, golds: str | Iterable[str]) -> float:
    """Max SQuAD token-overlap F1 of the prediction against each gold answer."""
    usable = _usable_golds(pred, golds)
    if not usable:
        return 0.0
    pred_tokens = normalize_answer(pred).split()
    return max(_f1(pred_tokens, normalize_answer(g).split()) for g in usable)


def _cuad_words(text: str) -> set[str]:
    """CUAD word set: drop ``. , ; :``, lowercase, treat ``/`` as a space, split on spaces."""
    return set(text.translate(_CUAD_REMOVED).lower().replace("/", " ").split())


def cuad_jaccard_match(pred: str, golds: str | Iterable[str], category: str | None = None) -> float:
    """1.0 if the prediction matches any gold answer under the official CUAD rule, else 0.0.

    A match is a word-set Jaccard >= ``CUAD_JACCARD_THRESHOLD``. For the ``Parties`` category
    a prediction also matches when a gold answer is a (case-sensitive) substring of it, as in
    CUAD ``evaluate.py``. Words are split on any whitespace (the official script splits on
    single spaces, which only differs for newlines and runs of spaces); two texts with no words
    left do not match.
    """
    usable = _usable_golds(pred, golds)
    pred_words = _cuad_words(pred)
    for gold in usable:
        if category == "Parties" and gold in pred:
            return 1.0
        gold_words = _cuad_words(gold)
        union = pred_words | gold_words
        if union and len(pred_words & gold_words) / len(union) >= CUAD_JACCARD_THRESHOLD:
            return 1.0
    return 0.0


def semantic_similarity(pred: str, golds: str | Iterable[str],
                        embedder: PassageEncoder) -> float:
    """Max cosine similarity between the prediction and each gold answer embedding.

    Prediction and golds are encoded in one ``encode_passages`` call. bge-m3 encodes queries
    and passages identically except for truncation, and passages keep up to 1024 tokens
    (every CUAD gold answer fits; the longest is 685) where queries stop at 256. Text beyond
    the embedder's passage limit is truncated. Vectors are re-normalised defensively (a zero
    vector has similarity 0.0).
    """
    usable = _usable_golds(pred, golds)
    if not usable:
        return 0.0
    dense = np.asarray(embedder.encode_passages([pred, *usable]).dense, dtype=np.float64)
    norms = np.linalg.norm(dense, axis=1, keepdims=True)
    dense = dense / np.where(norms == 0.0, 1.0, norms)
    return float(np.max(dense[1:] @ dense[0]))

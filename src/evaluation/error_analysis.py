"""Per-query error classification for retrieval and RAG runs (spec section 7).

Works only on per-query records written by the evaluators AFTER retrieval (and
generation) finished; it never influences retrieval or generation.

`classify` detects every condition that holds for a record. The primary error is the
first detected condition in PRIMARY_PRECEDENCE; all other detected conditions (including
the flag-only DENSE_MISS / SPARSE_MISS) are returned as flags, in ERROR_TYPES order.
ANNOTATION_ALIGNMENT_ERROR is primary only when the query has no aligned span to score or
another primary error also holds; on an otherwise clean query it is a flag.
"""
from __future__ import annotations

from collections.abc import Sequence

WRONG_DOCUMENT = "WRONG_DOCUMENT"
RIGHT_DOCUMENT_WRONG_CLAUSE = "RIGHT_DOCUMENT_WRONG_CLAUSE"
ANSWER_SPAN_SPLIT_ACROSS_CHUNKS = "ANSWER_SPAN_SPLIT_ACROSS_CHUNKS"
DENSE_MISS = "DENSE_MISS"
SPARSE_MISS = "SPARSE_MISS"
RRF_ORDERING_ERROR = "RRF_ORDERING_ERROR"
RERANKER_ERROR = "RERANKER_ERROR"
GENERATOR_HALLUCINATION = "GENERATOR_HALLUCINATION"
GENERATOR_INCOMPLETE = "GENERATOR_INCOMPLETE"
ANNOTATION_ALIGNMENT_ERROR = "ANNOTATION_ALIGNMENT_ERROR"

ERROR_TYPES = [
    WRONG_DOCUMENT, RIGHT_DOCUMENT_WRONG_CLAUSE, ANSWER_SPAN_SPLIT_ACROSS_CHUNKS,
    DENSE_MISS, SPARSE_MISS, RRF_ORDERING_ERROR, RERANKER_ERROR,
    GENERATOR_HALLUCINATION, GENERATOR_INCOMPLETE, ANNOTATION_ALIGNMENT_ERROR,
]
PRIMARY_PRECEDENCE = [
    ANNOTATION_ALIGNMENT_ERROR, ANSWER_SPAN_SPLIT_ACROSS_CHUNKS, WRONG_DOCUMENT,
    RERANKER_ERROR, RRF_ORDERING_ERROR, RIGHT_DOCUMENT_WRONG_CLAUSE,
    GENERATOR_HALLUCINATION, GENERATOR_INCOMPLETE,
]
JUDGE_FAILURE_MAX_SCORE = 2          # judge scores are 0-4; <= 2 counts as a failure

_SAMPLE_FIELDS = (
    "query_id", "document_id", "category", "question", "mode", "reranked", "scope",
    "relevant_chunk_ids", "span_containing_chunk_ids", "spans_split_across_chunks",
    "alignment_errors", "answer", "supported", "source_chunk_ids", "invalid_source_ids",
)
_RANK_STAGES = (
    ("dense", "dense_ids"), ("sparse", "sparse_ids"), ("rrf", "rrf_ids"),
    ("reranked", "reranked_ids"), ("final", "retrieved_chunk_ids"),
)


def _check_depths(k: int, fused_top_k: int | None) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if fused_top_k is not None and fused_top_k < 1:
        raise ValueError(f"fused_top_k must be >= 1 or None, got {fused_top_k}")


def _ids(record: dict, key: str) -> list[str]:
    return list(record.get(key) or [])


def _score(value: object) -> int | float | None:
    """A numeric judge score; None for missing, boolean or non-numeric values."""
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


def _judge_output(record: dict, name: str) -> dict:
    """Judge output for `name` ("correctness" | "faithfulness"); {} when absent.

    Looks for key `name` or `judge_{name}`, first in `record["judge"]` (when it is a dict),
    then on the record itself. The value is either the LLMJudge dict, or a bare score that
    is paired with the `unsupported_claims` stored next to it in the same container.
    """
    judge = record.get("judge")
    for container in ([judge] if isinstance(judge, dict) else []) + [record]:
        for key in (name, f"judge_{name}"):
            if key in container:
                value = container[key]
                if isinstance(value, dict):
                    return value
                return {name: value, "unsupported_claims": container.get("unsupported_claims")}
    return {}


def _judge_scores(record: dict) -> tuple[int | float | None, int | float | None, list[str]]:
    """(faithfulness, correctness, unsupported_claims) from the record's judge outputs.

    Unsupported claims must be a list (as LLMJudge returns); anything else is ignored.
    """
    faith = _judge_output(record, "faithfulness")
    claims = faith.get("unsupported_claims")
    return (_score(faith.get("faithfulness")),
            _score(_judge_output(record, "correctness").get("correctness")),
            list(claims) if isinstance(claims, list | tuple) else [])


def _generator_conditions(record: dict) -> set[str]:
    faithfulness, correctness, claims = _judge_scores(record)
    if claims or (faithfulness is not None and faithfulness <= JUDGE_FAILURE_MAX_SCORE):
        return {GENERATOR_HALLUCINATION}
    if correctness is not None and correctness <= JUDGE_FAILURE_MAX_SCORE:
        return {GENERATOR_INCOMPLETE}
    return set()


def _conditions(record: dict, k: int, fused_top_k: int | None) -> set[str]:
    """Every error condition that holds for one per-query record."""
    found: set[str] = set()
    if (record.get("alignment_errors") or 0) > 0:
        found.add(ANNOTATION_ALIGNMENT_ERROR)
    gold = set(_ids(record, "relevant_chunk_ids"))
    if not gold:                       # unanswerable (or fully misaligned): nothing to score
        return found

    mode = record["mode"]
    dense, sparse = _ids(record, "dense_ids"), _ids(record, "sparse_ids")
    rrf = _ids(record, "rrf_ids")
    if mode in ("dense", "hybrid") and not gold & set(dense):
        found.add(DENSE_MISS)
    if mode in ("sparse", "hybrid") and not gold & set(sparse):
        found.add(SPARSE_MISS)

    if gold & set(_ids(record, "retrieved_chunk_ids")[:k]):
        return found | _generator_conditions(record)

    if record.get("spans_split_across_chunks"):
        found.add(ANSWER_SPAN_SPLIT_ACROSS_CHUNKS)
    top_documents = _ids(record, "retrieved_document_ids")[:k]
    found.add(RIGHT_DOCUMENT_WRONG_CLAUSE if record["document_id"] in top_documents
              else WRONG_DOCUMENT)
    # How deep a stage's list is passed on: the reranker's candidate pool when reranking
    # (None = the stored lists), otherwise the final top-k itself.
    reranked = bool(record.get("reranked"))
    depth = fused_top_k if reranked else k
    if reranked and gold & set({"hybrid": rrf, "dense": dense, "sparse": sparse}[mode][:depth]):
        found.add(RERANKER_ERROR)
    if (mode == "hybrid" and gold & set(dense[:depth] + sparse[:depth])
            and not gold & set(rrf[:depth])):
        found.add(RRF_ORDERING_ERROR)
    return found


def classify(record: dict, k: int = 5, *, fused_top_k: int | None = None) -> dict:
    """{"primary": error type | None, "flags": [other detected types]} for one record.

    Retrieval hit = a relevant chunk in the final top-k. Retrieval error types apply only
    to misses; generator error types only to hits. A record with no relevant chunks is
    scored only for ANNOTATION_ALIGNMENT_ERROR.

    `fused_top_k` is the number of candidates the reranker scored (retrieval.fused_top_k):
    the top of `rrf_ids` in hybrid mode, of the leg list in dense/sparse mode. None means
    the stored lists are exactly those candidates. It only matters for reranked records:
    RERANKER_ERROR = gold in that pool but not in the final top-k; RRF_ORDERING_ERROR = gold
    in some leg's top `fused_top_k` but not in the top `fused_top_k` of `rrf_ids`. Without a
    reranker the fused top-k is the output, so RRF_ORDERING_ERROR requires fusion to push
    gold out of the top-k a leg had it in; a leg that ranked gold below k is not RRF's fault.
    """
    _check_depths(k, fused_top_k)
    found = _conditions(record, k, fused_top_k)
    candidates = [t for t in PRIMARY_PRECEDENCE if t in found]
    if candidates == [ANNOTATION_ALIGNMENT_ERROR] and _ids(record, "relevant_chunk_ids"):
        candidates = []                # the pipeline succeeded on the aligned spans
    primary = candidates[0] if candidates else None
    return {"primary": primary, "flags": [t for t in ERROR_TYPES if t in found and t != primary]}


def _first_rank(ids: Sequence[str], gold: set[str]) -> int | None:
    return next((rank for rank, cid in enumerate(ids, start=1) if cid in gold), None)


def _sample(record: dict, result: dict, k: int) -> dict:
    """Record trimmed to the fields needed to inspect an error, plus gold ranks per stage."""
    gold = set(_ids(record, "relevant_chunk_ids"))
    sample = {f: record[f] for f in _SAMPLE_FIELDS if f in record}
    sample["retrieved_chunk_ids"] = _ids(record, "retrieved_chunk_ids")[:k]
    sample["retrieved_document_ids"] = _ids(record, "retrieved_document_ids")[:k]
    sample["gold_ranks"] = {stage: _first_rank(_ids(record, key), gold)
                            for stage, key in _RANK_STAGES}
    faithfulness, correctness, claims = _judge_scores(record)
    if faithfulness is not None or claims:
        sample["faithfulness"], sample["unsupported_claims"] = faithfulness, claims
    if correctness is not None:
        sample["correctness"] = correctness
    sample.update(result)
    return sample


def analyze(per_query: list[dict], k: int = 5, samples_per_type: int = 10, *,
            fused_top_k: int | None = None) -> dict:
    """Error counts and rates (primary and flag) per type, plus trimmed example records.

    Retrieval and generator errors can only occur on queries with relevant chunks, so their
    rates divide by `n_with_relevant`; ANNOTATION_ALIGNMENT_ERROR rates divide by
    `n_queries` (`rate_denominators` names the denominator of each type). A rate with an
    empty denominator is 0.0. `n_without_error` counts every query without a primary error,
    `n_with_relevant_without_error` only the scorable ones. Samples for a type prefer
    records where it is the primary error, then flagged ones. See `classify` for
    `fused_top_k`.
    """
    _check_depths(k, fused_top_k)
    counts = dict.fromkeys(ERROR_TYPES, 0)
    flag_counts = dict.fromkeys(ERROR_TYPES, 0)
    primary_samples: dict[str, list[dict]] = {t: [] for t in ERROR_TYPES}
    flag_samples: dict[str, list[dict]] = {t: [] for t in ERROR_TYPES}
    sizes = {"n_queries": len(per_query), "n_with_relevant": 0}
    n_without_error = n_with_relevant_without_error = 0
    for record in per_query:
        has_relevant = bool(_ids(record, "relevant_chunk_ids"))
        sizes["n_with_relevant"] += has_relevant
        result = classify(record, k, fused_top_k=fused_top_k)
        if result["primary"] is None:
            n_without_error += 1
            n_with_relevant_without_error += has_relevant
        labelled = [(result["primary"], counts, primary_samples)] if result["primary"] else []
        labelled += [(flag, flag_counts, flag_samples) for flag in result["flags"]]
        for error_type, counter, samples in labelled:
            counter[error_type] += 1
            if len(samples[error_type]) < samples_per_type:
                samples[error_type].append(_sample(record, result, k))

    denominators = {t: "n_queries" if t == ANNOTATION_ALIGNMENT_ERROR else "n_with_relevant"
                    for t in ERROR_TYPES}

    def rates(counter: dict[str, int]) -> dict[str, float]:
        return {t: c / sizes[denominators[t]] if sizes[denominators[t]] else 0.0
                for t, c in counter.items()}

    return {
        "k": k,
        "fused_top_k": fused_top_k,
        **sizes,
        "n_without_error": n_without_error,
        "n_with_relevant_without_error": n_with_relevant_without_error,
        "counts": counts,
        "rates": rates(counts),
        "flag_counts": flag_counts,
        "flag_rates": rates(flag_counts),
        "rate_denominators": denominators,
        "samples": {t: (primary_samples[t] + flag_samples[t])[:samples_per_type]
                    for t in ERROR_TYPES},
    }

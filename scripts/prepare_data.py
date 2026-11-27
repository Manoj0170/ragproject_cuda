"""Prepare CUAD for indexing and evaluation (plan section 14, spec section 9).

Reads ``paths.cuad_json`` and the official split files in ``paths.split_dir`` and writes,
under ``paths.processed_dir``:

    contracts/contracts.jsonl               annotation-free ContractDocuments (retrieval side)
    chunks/chunks_<strategy>.jsonl          chunks per strategy (retrieval side)
    evaluation/annotations.jsonl            answer spans, raw + normalized offsets
    evaluation/queries.jsonl                one BenchmarkQuery per CUAD qa (contract x category)
    evaluation/splits.json                  contract -> train/dev/test and split provenance
    evaluation/relevance_<strategy>.jsonl   annotation spans mapped onto chunk ids
    manifest_<strategy>.json                sha256 of the contracts, queries, chunks and
                                            relevance files that strategy was built with
    stats.json                              counts, alignment, chunk sizes, relevance coverage

Output is deterministic (CUAD order, no timestamps). Everything is computed before the
first file is written, and stats.json is written last. A strategy that is not rebuilt keeps
its files; when they no longer match the new contracts or queries, the factory loaders (and
so build_index) refuse them until that strategy is rebuilt.

Usage: python scripts/prepare_data.py [--limit N]
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import statistics
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

from src import factory
from src.chunking.chunk_utils import TokenCounter
from src.config import load_config, resolve_path
from src.data.annotation_loader import load_annotations
from src.data.cuad_loader import contracts_from_entries, load_cuad_json
from src.data.schemas import (
    AnnotationRecord,
    BenchmarkQuery,
    Chunk,
    ChunkRelevance,
    ContractDocument,
    Split,
)
from src.data.splits import assign_splits, load_official_split
from src.evaluation.ground_truth import build_queries, build_relevance, is_aligned
from src.utils.hashing import file_sha256
from src.utils.io import write_json, write_jsonl
from src.utils.logging import get_logger

logger = get_logger("prepare_data")

SPLITS: tuple[Split, ...] = ("train", "dev", "test")
EXIT_INPUT_ERROR = 2


class InputError(Exception):
    """A missing or invalid input, reported as a one-line message (no traceback)."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=_positive_int, default=None,
                        help="only the first N contracts in CUAD order "
                             "(default: dataset.contract_limit)")
    return parser.parse_args(argv)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return number


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def token_count_stats(counts: list[int]) -> dict[str, float] | None:
    """min / median / p95 (nearest rank) / max / mean of chunk token counts."""
    if not counts:
        return None
    ordered = sorted(counts)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return {"min": ordered[0], "median": statistics.median(ordered), "p95": p95,
            "max": ordered[-1], "mean": round(statistics.fmean(ordered), 2)}


def split_stats(docs: list[ContractDocument], splits: Mapping[str, Split],
                queries: list[BenchmarkQuery]) -> dict[str, Any]:
    contracts = dict.fromkeys(SPLITS, 0)
    for doc in docs:
        contracts[splits[doc.title]] += 1
    by_split = {s: {"total": 0, "answerable": 0, "unanswerable": 0} for s in SPLITS}
    for query in queries:
        row = by_split[query.split]
        row["total"] += 1
        row["answerable" if query.is_answerable else "unanswerable"] += 1
    answerable = sum(q.is_answerable for q in queries)
    return {
        "contracts": {"total": len(docs), "by_split": contracts},
        "queries": {
            "total": len(queries), "answerable": answerable,
            "unanswerable": len(queries) - answerable,
            # CUAD lists answers, but none of them aligned to the text.
            "answers_but_no_aligned_span": sum(bool(q.annotation_ids) and not q.is_answerable
                                               for q in queries),
            "by_split": by_split,
        },
    }


def alignment_stats(annotations: list[AnnotationRecord]) -> dict[str, int]:
    realigned = sum(a.alignment_ok and bool(a.alignment_note) for a in annotations)
    unaligned = sum(not a.alignment_ok for a in annotations)
    return {
        "spans": len(annotations),
        "exact": len(annotations) - realigned - unaligned,
        "realigned": realigned,
        "unaligned": unaligned,
        "empty_normalized_span": sum(a.alignment_ok and not is_aligned(a) for a in annotations),
        "usable": sum(is_aligned(a) for a in annotations),
    }


def chunk_stats(chunks_by_document: Mapping[str, list[Chunk]]) -> dict[str, Any]:
    chunks = [c for doc_chunks in chunks_by_document.values() for c in doc_chunks]
    return {
        "chunks": len(chunks),
        "documents": len(chunks_by_document),
        "documents_without_chunks": sum(not c for c in chunks_by_document.values()),
        "section_title_rate": _ratio(sum(c.section_title is not None for c in chunks),
                                     len(chunks)),
        "token_count": token_count_stats([c.token_count for c in chunks]),
    }


def relevance_stats(queries: list[BenchmarkQuery],
                    relevance: list[ChunkRelevance]) -> dict[str, Any]:
    """Coverage over answerable queries (the ones retrieval metrics are computed on)."""
    answerable = {q.query_id for q in queries if q.is_answerable}
    rows = [r for r in relevance if r.query_id in answerable]
    n = len(rows)
    with_relevant = sum(bool(r.relevant_chunk_ids) for r in rows)
    with_containing = sum(bool(r.span_containing_chunk_ids) for r in rows)
    split = sum(r.spans_split_across_chunks for r in rows)
    return {
        "answerable_queries": n,
        "with_relevant_chunk": with_relevant,
        "relevant_coverage": _ratio(with_relevant, n),
        "with_span_containing_chunk": with_containing,
        "span_containing_coverage": _ratio(with_containing, n),
        "spans_split_across_chunks": split,
        "spans_split_across_chunks_rate": _ratio(split, n),
        "mean_relevant_chunks": (round(statistics.fmean(len(r.relevant_chunk_ids)
                                                        for r in rows), 3) if n else None),
        "alignment_errors": sum(r.alignment_errors for r in relevance),
    }


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #

def _load_entries(cfg: Mapping[str, Any]) -> tuple[list[dict], Path]:
    path = resolve_path(cfg["paths"]["cuad_json"])
    if not path.is_file():
        raise InputError(f"CUAD json not found at {path} (paths.cuad_json); download "
                         "CUAD_v1 and place CUAD_v1.json there")
    try:
        return load_cuad_json(path), path
    except (ValueError, KeyError, TypeError) as exc:
        raise InputError(f"{path} is not CUAD SQuAD-format json: {exc}") from exc


def _assign_splits(cfg: Mapping[str, Any], titles: list[str]) -> tuple[dict[str, Split], str]:
    split_dir = resolve_path(cfg["paths"]["split_dir"])
    try:
        official = load_official_split(split_dir)
        splits = assign_splits(titles, official or None,
                               dev_fraction=cfg["dataset"]["dev_fraction_of_train"],
                               seed=cfg["project"]["seed"])
    except ValueError as exc:
        raise InputError(f"invalid official split in {split_dir}: {exc}") from exc
    if not official:
        logger.warning("no official CUAD split files in %s: using the hash fallback split, "
                       "which differs from CUAD's official test set", split_dir)
    return splits, "official" if official else "hash_fallback"


def _warn_empty_splits(contract_counts: Mapping[str, int], limit: int | None) -> None:
    empty = [s for s in SPLITS if contract_counts[s] == 0]
    if empty:
        reason = f" with --limit {limit}" if limit else ""
        logger.warning("split(s) %s have no contracts%s: evaluating on them yields no "
                       "queries; raise --limit or drop it", ", ".join(empty), reason)


def _chunk_all(cfg: Mapping[str, Any], strategy: str, docs: list[ContractDocument],
               counter: TokenCounter) -> dict[str, list[Chunk]]:
    chunker = factory.build_chunker(cfg, strategy, counter=counter)
    return {doc.document_id: chunker.chunk(doc) for doc in docs}


def _check_tokenizer(cfg: Mapping[str, Any], counter: TokenCounter) -> None:
    try:
        counter.count("tokenizer check")
    except OSError as exc:
        raise InputError(
            f"cannot load tokenizer {cfg['chunking']['tokenizer']!r}: {exc}. With "
            f"HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')} it must already be in the local "
            "Hugging Face cache (set HF_HUB_OFFLINE=0 to download it)") from exc


def run(cfg: Mapping[str, Any], strategies: list[str], limit: int | None) -> dict[str, Any]:
    """Build and write every processed artifact; returns the stats written to stats.json."""
    started = time.perf_counter()
    paths = factory.processed_paths(cfg)
    entries, cuad_path = _load_entries(cfg)
    docs, norm_results = contracts_from_entries(entries, factory.build_normalizer(cfg), limit)
    documents_by_title = {doc.title: doc for doc in docs}
    logger.info("loaded %d contracts from %s", len(docs), cuad_path)

    annotations = load_annotations(entries, documents_by_title, norm_results)
    splits, split_source = _assign_splits(cfg, [doc.title for doc in docs])
    queries = build_queries(entries, documents_by_title, annotations, splits)
    counts = split_stats(docs, splits, queries)
    _warn_empty_splits(counts["contracts"]["by_split"], limit)
    logger.info("%d annotation spans, %d queries (%d answerable)", len(annotations),
                len(queries), counts["queries"]["answerable"])

    counter = factory.build_token_counter(cfg)
    _check_tokenizer(cfg, counter)
    annotations_by_id = {a.annotation_id: a for a in annotations}
    chunked: dict[str, tuple[dict[str, list[Chunk]], list[ChunkRelevance]]] = {}
    for strategy in strategies:
        t0 = time.perf_counter()
        chunks_by_document = _chunk_all(cfg, strategy, docs, counter)
        relevance = build_relevance(queries, annotations_by_id, chunks_by_document, strategy)
        chunked[strategy] = (chunks_by_document, relevance)
        logger.info("%s: %d chunks in %.1fs", strategy,
                    sum(len(c) for c in chunks_by_document.values()), time.perf_counter() - t0)

    stats: dict[str, Any] = {
        "source": {"cuad_json": str(cuad_path), "cuad_json_sha256": file_sha256(cuad_path),
                   "split_dir": str(resolve_path(cfg["paths"]["split_dir"]))},
        "limit": limit,
        "split_source": split_source,
        **counts,
        "alignment": alignment_stats(annotations),
        "strategies": list(strategies),
        "chunking": {s: {**chunk_stats(chunked[s][0]),
                         "relevance": relevance_stats(queries, chunked[s][1])}
                     for s in strategies},
        "config": {key: cfg[key] for key in ("dataset", "normalization", "chunking")},
    }

    write_jsonl(paths.contracts, docs)
    write_jsonl(paths.annotations, annotations)
    write_jsonl(paths.queries, queries)
    write_json(paths.splits, {
        "split_source": split_source,
        "seed": cfg["project"]["seed"],
        "dev_fraction_of_train": cfg["dataset"]["dev_fraction_of_train"],
        "note": ("test = official CUAD test contracts; dev = project-defined seeded sample "
                 "of official train contracts; train = the rest" if split_source == "official"
                 else "sha1-hash 70/15/15 fallback (no official split files found)"),
        "counts": counts["contracts"]["by_split"],
        "contracts": [{"document_id": d.document_id, "title": d.title,
                       "split": splits[d.title]} for d in docs],
    })
    for strategy, (chunks_by_document, relevance) in chunked.items():
        write_jsonl(paths.chunks(strategy),
                    (c for doc in docs for c in chunks_by_document[doc.document_id]))
        write_jsonl(paths.relevance(strategy), relevance)
        factory.write_manifest(cfg, strategy)
    write_json(paths.stats, stats)
    logger.info("wrote processed data to %s in %.1fs", paths.root, time.perf_counter() - started)
    return stats


def main(argv: list[str] | None = None, cfg: Mapping[str, Any] | None = None) -> int:
    args = parse_args(argv)
    cfg = cfg if cfg is not None else load_config()
    logging.getLogger().setLevel(str(cfg["logging"]["level"]).upper())
    limit = args.limit if args.limit is not None else cfg["dataset"].get("contract_limit")
    strategies = list(factory.STRATEGIES)
    try:
        run(cfg, strategies, limit)
    except InputError as exc:
        logger.error("%s", exc)
        return EXIT_INPUT_ERROR
    return 0


if __name__ == "__main__":
    sys.exit(main())

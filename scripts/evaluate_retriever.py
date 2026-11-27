"""Evaluate retrieval against CUAD ground truth (plan sections 7 and 14, spec section 9).

Runs RetrievalEvaluator over the scorable queries of one split and writes the run with
``write_run`` (metrics, predictions and error analysis under ``paths.outputs_dir``). Defaults
come from the config: mode and reranker from ``retrieval``, split, scope, query style, ks and
depth from ``evaluation``. A split that contains the held-out test contracts (``test`` or
``all``) is refused unless ``--final`` is passed, and ``--final`` is refused for any other
split, so nothing is tuned on test and only the final run is labelled final.

The collection must index exactly the processed chunks (same point count, sampled points
match their chunk). Latency: the models are warmed up before the first query, and a query
whose reranker scores came from the rerank cache has no ``reranking``/``total`` latency (it
was not measured); ``--rerank-cache false`` re-scores, and so times, every query.

Also holds the CLI helpers shared by scripts/run_ablations.py and scripts/evaluate_rag.py.
Exit codes: 2 for invalid or missing inputs, 3 when Qdrant is unreachable.

Usage: python scripts/evaluate_retriever.py [--mode dense|sparse|hybrid] [--reranker true|false]
           [--scope global|contract] [--split dev|test|train|all]
           [--query-style natural|natural_with_contract|cuad_original]
           [--collection NAME] [--limit N]
           [--k-values 1 3 5 10] [--rerank-cache true|false] [--final]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, get_args

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

from src import factory
from src.config import collection_name, load_config
from src.data.schemas import (
    BenchmarkQuery,
    ChunkRelevance,
    QueryStyle,
    RetrievalMode,
    RetrievalResult,
    RetrievalScope,
    Split,
)
from src.evaluation.evaluator import RetrievalEvaluator, write_run
from src.utils.logging import get_logger
from src.vectorstore.indexer import point_id

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from src.retrieval.hybrid_retriever import QueryEmbedder

logger = get_logger("evaluate_retriever")

EXIT_INPUT_ERROR = 2
EXIT_QDRANT_UNREACHABLE = 3
MODES: tuple[str, ...] = get_args(RetrievalMode)
SCOPES: tuple[str, ...] = get_args(RetrievalScope)
QUERY_STYLES: tuple[str, ...] = get_args(QueryStyle)
#: ``all`` evaluates every split (and therefore includes test).
SPLIT_CHOICES: tuple[str, ...] = (*get_args(Split), "all")
#: Splits that contain the held-out test contracts: only these need, and allow, ``--final``.
FINAL_SPLITS: tuple[str, ...] = ("test", "all")
#: Evenly spaced chunks whose Qdrant points ``check_collection`` compares with the chunks file.
INDEX_SAMPLE = 16
WARM_UP_TEXT = "warm-up"
#: Latency stages a query cannot report when its reranker scores came from the rerank cache.
CACHED_RERANK_STAGES = ("reranking", "total")
_TRUE, _FALSE = frozenset({"true", "yes", "1"}), frozenset({"false", "no", "0"})
_METRIC_HEADERS = {"recall": "Recall", "span_hit": "Span Hit", "document_hit": "Document Hit",
                   "precision": "Precision", "ndcg": "nDCG", "mrr": "MRR"}


class ScriptError(Exception):
    """A failure reported as a one-line message (no traceback) with an exit code."""

    def __init__(self, message: str, exit_code: int = EXIT_INPUT_ERROR) -> None:
        super().__init__(message)
        self.exit_code = exit_code


# --------------------------------------------------------------------------- #
# Shared CLI helpers
# --------------------------------------------------------------------------- #

def str2bool(value: str) -> bool:
    """argparse type for ``true``/``false`` (also yes/no, 1/0)."""
    text = value.strip().lower()
    if text in _TRUE or text in _FALSE:
        return text in _TRUE
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return number


def configure_logging(cfg: Mapping[str, Any]) -> None:
    logging.getLogger().setLevel(str(cfg["logging"]["level"]).upper())
    logging.getLogger("httpx").setLevel(logging.WARNING)   # one INFO line per Qdrant request


def choice(value: str, choices: Sequence[str], name: str) -> str:
    """``value`` if it is one of ``choices`` (validates config-provided defaults)."""
    if value not in choices:
        raise ScriptError(f"{name} must be one of {tuple(choices)}, got {value!r}")
    return value


def split_filter(split: str) -> Split | None:
    """The evaluator's ``split`` argument: None for ``all``."""
    return None if split == "all" else split  # type: ignore[return-value]


def check_final(split: str, final: bool) -> None:
    """Refuse a split containing the held-out test contracts unless ``--final`` was given, and
    ``--final`` for any other split (so a tuning run is never labelled final)."""
    if split in FINAL_SPLITS and not final:
        raise ScriptError(
            f"--split {split} includes the held-out test contracts. Tune on dev; pass --final "
            "only for the single final run on test")
    if final and split not in FINAL_SPLITS:
        raise ScriptError(f"--final marks the single final run on the held-out test contracts "
                          f"(--split {' or '.join(FINAL_SPLITS)}); drop it for --split {split}")


def load_eval_inputs(cfg: Mapping[str, Any],
                     strategy: str) -> tuple[list[BenchmarkQuery], dict[str, ChunkRelevance]]:
    """All benchmark queries and the ``strategy`` relevance map (ScriptError if unusable)."""
    try:
        return factory.load_queries(cfg), factory.load_relevance(cfg, strategy)
    except (FileNotFoundError, ValueError) as exc:   # missing, invalid or stale processed files
        raise ScriptError(f"cannot load the {strategy} evaluation inputs: {exc}") from exc


def connect_qdrant(cfg: Mapping[str, Any]) -> QdrantClient:
    client = factory.build_qdrant(cfg)
    try:
        client.get_collections()
    except Exception as exc:  # any transport/HTTP failure means we cannot retrieve
        raise ScriptError(
            f"Qdrant is unreachable at {cfg['qdrant']['url']} ({type(exc).__name__}: {exc}); "
            "start it with `docker compose up -d qdrant` or set QDRANT_URL",
            EXIT_QDRANT_UNREACHABLE) from exc
    return client


def check_collection(cfg: Mapping[str, Any], client: QdrantClient, collection: str,
                     strategy: str) -> int:
    """Point count of ``collection``; ScriptError unless it indexes exactly the processed chunks.

    The collection must exist, hold ``strategy`` points, have one point per chunk of
    ``chunks_<strategy>.jsonl`` (a ``build_index --limit`` index does not) and, for evenly
    spaced sample chunks, a point with that chunk's document and text. Chunk ids repeat across
    prepare_data runs, so the texts are what expose an index built from another run.
    """
    hint = "run: python scripts/build_index.py"
    if not client.collection_exists(collection):
        raise ScriptError(f"Qdrant collection {collection!r} does not exist; {hint}")
    hint += " --recreate"
    first, _ = client.scroll(collection, limit=1, with_payload=["chunking_strategy"],
                             with_vectors=False)
    if not first:
        raise ScriptError(f"Qdrant collection {collection!r} is empty; {hint}")
    found = (first[0].payload or {}).get("chunking_strategy")
    if found is not None and found != strategy:
        raise ScriptError(f"Qdrant collection {collection!r} holds {found!r} chunks, but the "
                          f"{strategy!r} relevance labels were requested")
    try:
        chunks = factory.load_chunks(cfg, strategy)
    except (FileNotFoundError, ValueError) as exc:   # missing, invalid or stale processed files
        raise ScriptError(f"cannot load the {strategy} chunks: {exc}") from exc
    points = client.count(collection, exact=True).count
    if points != len(chunks):
        raise ScriptError(
            f"Qdrant collection {collection!r} holds {points} points but chunks_{strategy}.jsonl "
            f"has {len(chunks)} chunks (a partial `build_index --limit` index, or one built from "
            f"another prepare_data run); {hint}")
    sample = chunks[::max(1, len(chunks) // INDEX_SAMPLE)]
    stored = {str(record.id): record.payload or {} for record in client.retrieve(
        collection, ids=[point_id(chunk.chunk_id) for chunk in sample],
        with_payload=["document_id", "text"], with_vectors=False)}
    stale = [chunk.chunk_id for chunk in sample
             if (payload := stored.get(point_id(chunk.chunk_id))) is None
             or (payload.get("document_id"), payload.get("text")) != (chunk.document_id,
                                                                      chunk.text)]
    if stale:
        raise ScriptError(
            f"Qdrant collection {collection!r} does not match chunks_{strategy}.jsonl: "
            f"{len(stale)} of {len(sample)} sampled chunks (e.g. {stale[0]}) are missing or have "
            f"another text; the index was built from another prepare_data run; {hint}")
    return points


class ModelWarmUp:
    """Runs the embedder and the reranker once, before the first timed query (idempotent).

    Model weights load lazily on first use; without a warm-up that load is timed as the first
    query's latency. The reranker is warmed through ``score`` (CrossEncoderReranker), which
    bypasses the rerank cache; a reranker without ``score`` (or None) is not warmed.
    """

    def __init__(self, embedder: QueryEmbedder, reranker: object | None = None) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.done = False

    def __call__(self) -> None:
        if self.done:
            return
        self.embedder.encode_queries([WARM_UP_TEXT])
        score = getattr(self.reranker, "score", None)
        if score is not None:
            score(WARM_UP_TEXT, [WARM_UP_TEXT])
        self.done = True


def rerank_cache_counts(reranker: object | None) -> dict[str, int] | None:
    """Lookups the reranker's score cache answered (``hits``) and missed so far; None when
    there is no cache."""
    cache = getattr(reranker, "cache", None)
    return None if cache is None else {"hits": cache.hits, "misses": cache.misses}


def cache_answered(before: Mapping[str, int] | None, after: Mapping[str, int] | None) -> bool:
    """Whether the score cache answered a lookup between two ``rerank_cache_counts``."""
    return before is not None and after is not None and after["hits"] > before["hits"]


def without_cached_rerank(latency: Mapping[str, float]) -> dict[str, float]:
    """``latency`` without the stages a cache-served rerank did not measure."""
    return {stage: ms for stage, ms in latency.items() if stage not in CACHED_RERANK_STAGES}


class ModelRetriever(Protocol):
    """A retriever that exposes its config and reranker (HybridRetriever, SharedLegRetriever)."""

    cfg: dict[str, Any]
    reranker: Any

    def retrieve(self, question: str, mode: RetrievalMode = "hybrid", use_reranker: bool = True,
                 top_k: int | None = None, document_id: str | None = None) -> RetrievalResult: ...


class TimedRetriever:
    """Evaluation wrapper that keeps model loading and cached reranker scores out of latency.

    ``warm_up`` runs before every query (it only works once). When the rerank cache answered
    any score lookup of a query, the scores were not computed, so that query's ``reranking``
    and ``total`` stages are dropped from ``latency_ms`` and the latency statistics of those
    stages cover the timed queries only.
    """

    def __init__(self, retriever: ModelRetriever, warm_up: Callable[[], None]) -> None:
        self.retriever = retriever
        self.cfg = retriever.cfg
        self.warm_up = warm_up

    def retrieve(self, question: str, mode: RetrievalMode = "hybrid", use_reranker: bool = True,
                 top_k: int | None = None, document_id: str | None = None) -> RetrievalResult:
        self.warm_up()
        reranker = self.retriever.reranker if use_reranker else None
        before = rerank_cache_counts(reranker)
        result = self.retriever.retrieve(question, mode=mode, use_reranker=use_reranker,
                                         top_k=top_k, document_id=document_id)
        if cache_answered(before, rerank_cache_counts(reranker)):
            result = result.model_copy(
                update={"latency_ms": without_cached_rerank(result.latency_ms)})
        return result


def untimed_queries(records: Sequence[Mapping[str, Any]]) -> int:
    """Reranked queries without a reranking latency (their scores came from the cache)."""
    return sum(1 for r in records if r["reranked"] and "reranking" not in r["latency_ms"])


def rerank_cache_summary(reranker: object | None, before: Mapping[str, int] | None,
                         records: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Run ``extra``: whether a score cache was used, its hits and misses during the run, and
    the reranked queries left untimed because of it. None when nothing was reranked."""
    if reranker is None:
        return None
    after = rerank_cache_counts(reranker)
    used = {key: after[key] - before[key] for key in after} if after and before else {
        "hits": None, "misses": None}
    return {"enabled": after is not None, **used, "untimed_queries": untimed_queries(records)}


def untimed_note(summary: Mapping[str, Any] | None, n_queries: int) -> str | None:
    """One line explaining untimed reranking latency, or None when every query was timed."""
    if not summary or not summary["untimed_queries"]:
        return None
    return (f"Latency: {summary['untimed_queries']} of {n_queries} queries got their reranker "
            "scores from the rerank cache, so their reranking and total latency is not "
            "reported (--rerank-cache false times every query)")


@contextmanager
def model_errors() -> Iterator[None]:
    """Report an OSError (model files missing from the HF cache, disk errors) as ScriptError."""
    try:
        yield
    except OSError as exc:
        raise ScriptError(
            f"{type(exc).__name__}: {exc}. With HF_HUB_OFFLINE="
            f"{os.environ.get('HF_HUB_OFFLINE')} the model weights must already be in the local "
            "Hugging Face cache (set HF_HUB_OFFLINE=0 to download them)") from exc


def fmt(value: object, digits: int = 3) -> str:
    """Table cell: floats rounded, None as ``n/a``, booleans as yes/no."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def metric_header(key: str) -> str:
    """``recall@5`` -> ``Recall@5``; ``mrr`` -> ``MRR``."""
    name, _, k = key.partition("@")
    return _METRIC_HEADERS.get(name, name) + (f"@{k}" if k else "")


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Column-aligned GitHub markdown table of pre-formatted cells."""
    widths = [max(len(str(cell)) for cell in column) for column in zip(headers, *rows, strict=True)]

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(str(c).ljust(w) for c, w in zip(cells, widths, strict=True)) + " |"

    return "\n".join([line(headers), line(["-" * w for w in widths]), *map(line, rows)])


def retrieval_table(metrics: Mapping[str, Any]) -> str:
    """Recall / Span Hit / Document Hit / nDCG per K, then MRR and nDCG@10."""
    ks = metrics["settings"]["ks"]
    ndcg_k = 10 if 10 in ks else max(ks)
    table = markdown_table(
        ["K", "Recall@K", "Span Hit@K", "Document Hit@K", "nDCG@K"],
        [[str(k), *(fmt(metrics.get(f"{name}@{k}"))
                    for name in ("recall", "span_hit", "document_hit", "ndcg"))] for k in ks])
    return f"{table}\n\nMRR {fmt(metrics.get('mrr'))} | nDCG@{ndcg_k} " \
           f"{fmt(metrics.get(f'ndcg@{ndcg_k}'))}"


def latency_table(metrics: Mapping[str, Any]) -> str:
    """Per-stage latency statistics (ms)."""
    rows = [[stage, str(s["n"]), fmt(s["mean"], 1), fmt(s["p50"], 1), fmt(s["p95"], 1)]
            for stage, s in metrics["latency_ms"].items()]
    return markdown_table(["Latency (ms)", "n", "mean", "p50", "p95"], rows)


def run_name(prefix: str, *parts: object) -> str:
    """Run name from its settings, e.g. ``retrieval_hybrid_rerank_global_dev_..._clause``."""
    return "_".join([prefix, *(str(part) for part in parts if part not in (None, ""))])


# --------------------------------------------------------------------------- #
# evaluate_retriever
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=MODES, default=None,
                        help="retrieval mode (default: retrieval.mode)")
    parser.add_argument("--reranker", type=str2bool, default=None, metavar="true|false",
                        help="rerank the candidates (default: retrieval.use_reranker)")
    parser.add_argument("--scope", choices=SCOPES, default=None,
                        help="global (main) or contract (diagnostic; default: evaluation.scope)")
    parser.add_argument("--split", choices=SPLIT_CHOICES, default=None,
                        help="query split (default: evaluation.split); test/all need --final")
    parser.add_argument("--query-style", choices=QUERY_STYLES, default=None,
                        help="question wording (default: evaluation.query_style)")
    parser.add_argument("--collection", default=None,
                        help="Qdrant collection (default: <qdrant.collection_prefix>_clause)")
    parser.add_argument("--limit", type=positive_int, default=None,
                        help="evaluate only the first N scorable queries")
    parser.add_argument("--k-values", type=positive_int, nargs="+", default=None,
                        help="cutoffs K (default: evaluation.ks)")
    add_rerank_cache_argument(parser)
    parser.add_argument("--final", action="store_true",
                        help="allow the held-out test split (the single final run)")
    return parser.parse_args(argv)


def add_rerank_cache_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rerank-cache", type=str2bool, default=True, metavar="true|false",
                        help="reuse reranker scores cached on disk (default: true); queries "
                             "served from the cache have no reranking or total latency, so "
                             "pass false to time every query")


def run(cfg: Mapping[str, Any], args: argparse.Namespace) -> Path:
    """Evaluate, write the run and print its summary; returns the metrics file path."""
    evaluation, retrieval = cfg["evaluation"], cfg["retrieval"]
    split = choice(args.split or evaluation["split"], SPLIT_CHOICES, "split")
    check_final(split, args.final)
    mode = choice(args.mode or retrieval["mode"], MODES, "mode")
    use_reranker = retrieval["use_reranker"] if args.reranker is None else args.reranker
    scope = choice(args.scope or evaluation["scope"], SCOPES, "scope")
    query_style = choice(args.query_style or evaluation["query_style"], QUERY_STYLES,
                         "query_style")
    strategy = factory.strategy_for(cfg)
    collection = args.collection or collection_name(cfg)
    ks = sorted(set(args.k_values or evaluation["ks"]))
    depth = max(evaluation["retrieval_depth"], max(ks))

    queries, relevance = load_eval_inputs(cfg, strategy)
    client = connect_qdrant(cfg)
    points = check_collection(cfg, client, collection, strategy)
    embedder = factory.build_embedder(cfg)
    reranker = factory.build_reranker(cfg, cached=args.rerank_cache) if use_reranker else None
    retriever = factory.build_retriever(cfg, strategy, collection, with_reranker=use_reranker,
                                        embedder=embedder, client=client, reranker=reranker)
    evaluator = RetrievalEvaluator(TimedRetriever(retriever, ModelWarmUp(embedder, reranker)),
                                   ks=ks, retrieval_depth=depth)
    cache_before = rerank_cache_counts(reranker)
    with model_errors():
        records, metrics = evaluator.evaluate(queries, relevance, mode, use_reranker, scope,
                                              query_style, limit=args.limit,
                                              split=split_filter(split))
    counts = metrics["counts"]
    if not records:
        raise ScriptError(f"no scorable queries in split {split!r} (counts: {counts})")

    name = run_name("retrieval", mode, "rerank" if use_reranker else "norerank", scope, split,
                    query_style, strategy, args.limit and f"limit{args.limit}")
    extra = {"script": "evaluate_retriever", "final": args.final, "split": split,
             "collection": collection, "points_in_collection": points, "k_values": ks,
             "limit": args.limit,
             "rerank_cache": rerank_cache_summary(reranker, cache_before, records)}
    path = write_run(name, cfg, records, metrics, extra=extra)
    print(f"Retrieval: mode={mode} reranker={fmt(use_reranker)} scope={scope} split={split} "
          f"query_style={query_style} strategy={strategy} collection={collection} "
          f"({points} points){' FINAL' if args.final else ''}")
    print(f"Queries: {counts['n_evaluated']} evaluated, {counts['n_scorable']} scorable, "
          f"{counts['n_in_split']} in split (skipped: {counts['skipped']})\n")
    print(retrieval_table(metrics) + "\n")
    print(latency_table(metrics) + "\n")
    note = untimed_note(extra["rerank_cache"], len(records))
    if note:
        print(note)
    print(f"Run file: {path}")
    return path


def main(argv: list[str] | None = None, cfg: Mapping[str, Any] | None = None) -> int:
    args = parse_args(argv)
    cfg = cfg if cfg is not None else load_config()
    configure_logging(cfg)
    try:
        run(cfg, args)
    except ScriptError as exc:
        logger.error("%s", exc)
        return exc.exit_code
    return 0


if __name__ == "__main__":
    sys.exit(main())

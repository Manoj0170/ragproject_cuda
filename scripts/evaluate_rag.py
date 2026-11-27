"""Evaluate end-to-end RAG on a seeded sample (plan sections 6-7 and 14, spec section 9).

Retrieves with the configured pipeline (``retrieval.mode`` / ``retrieval.use_reranker``),
generates grounded answers with DeepSeek, scores them (exact match, token F1, CUAD Jaccard
match, bge-m3 semantic similarity) and, with ``--judge true``, runs the correctness and
faithfulness judges. Every LLM response goes through the on-disk cache
(``generation.cache_dir``), so a re-run only pays for new requests. The run is written with
``write_run``; the printed summary adds LLM usage and an estimated cost from the verified
DeepSeek prices (docs/RESEARCH.md section 5; no estimate for a model without a verified
price). A split containing test contracts needs ``--final``, and ``--final`` is refused for
any other split. The generator sees only the question and the retrieved chunks; only the
correctness judge sees the gold answers. Retrieval latency follows scripts/evaluate_retriever.py
(models warmed up first; no reranking/total latency for cache-served reranker scores).

Exit codes: 2 for invalid or missing inputs (including a missing DEEPSEEK_API_KEY), 3 when
Qdrant is unreachable, 4 when DeepSeek refuses the key or account (HTTP 401/402/403).

Usage: python scripts/evaluate_rag.py [--split dev|test|train|all] [--sample N]
           [--include-unanswerable-fraction F] [--judge true|false] [--scope global|contract]
           [--query-style natural|natural_with_contract|cuad_original]
           [--collection NAME] [--rerank-cache true|false] [--final]
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

from scripts.evaluate_retriever import (
    QUERY_STYLES,
    SCOPES,
    SPLIT_CHOICES,
    ModelWarmUp,
    ScriptError,
    TimedRetriever,
    add_rerank_cache_argument,
    check_collection,
    check_final,
    choice,
    configure_logging,
    connect_qdrant,
    fmt,
    latency_table,
    load_eval_inputs,
    markdown_table,
    model_errors,
    positive_int,
    rerank_cache_counts,
    rerank_cache_summary,
    retrieval_table,
    run_name,
    split_filter,
    str2bool,
    untimed_note,
)
from src import factory
from src.config import collection_name, load_config
from src.evaluation.evaluator import RAGEvaluator, write_run
from src.generation.llm_client import MissingAPIKeyError
from src.utils.logging import get_logger

logger = get_logger("evaluate_rag")

EXIT_LLM_ERROR = 4
#: Verified DeepSeek prices by model id, USD per 1M tokens at peak hours: docs/RESEARCH.md
#: section 5 (verified 2026-09-13); off-peak is half price. Only a price lookup: the model
#: used always comes from ``generation.model``, and a model missing here gets no estimate.
PRICES_USD_PER_MILLION: dict[str, dict[str, float]] = {
    "deepseek-flash": {
        "prompt_cache_hit_tokens": 0.006,
        "prompt_cache_miss_tokens": 0.30,
        "completion_tokens": 1.20,
    },
}
OFF_PEAK_FACTOR = 0.5
JUDGE_SCORES = range(5)


def require_api_key(cfg: Mapping[str, Any]) -> None:
    """ScriptError when DEEPSEEK_API_KEY is not configured (checked before any work)."""
    if not cfg["generation"].get("api_key"):
        raise ScriptError("DEEPSEEK_API_KEY is not set: add it to the .env file in the project "
                          "root or export it (the key is only read from the environment)")


@contextmanager
def llm_errors() -> Iterator[None]:
    """Report a refused key or account (MissingAPIKeyError and subclasses) as ScriptError."""
    try:
        yield
    except MissingAPIKeyError as exc:
        raise ScriptError(f"DeepSeek refused the request: {exc}", EXIT_LLM_ERROR) from exc


def estimate_cost_usd(usage_totals: Mapping[str, Any] | None,
                      model: str) -> dict[str, Any] | None:
    """Estimated USD cost of billed usage at ``model``'s verified prices.

    None without usage or when ``PRICES_USD_PER_MILLION`` has no entry for ``model``. Prompt
    tokens the API reported as neither cache hit nor miss are priced as misses.
    """
    prices = PRICES_USD_PER_MILLION.get(model)
    if usage_totals is None or prices is None:
        return None
    tokens = {name: int(usage_totals.get(name) or 0) for name in prices}
    unreported = (int(usage_totals.get("prompt_tokens") or 0)
                  - tokens["prompt_cache_hit_tokens"] - tokens["prompt_cache_miss_tokens"])
    tokens["prompt_cache_miss_tokens"] += max(unreported, 0)
    peak = sum(tokens[name] * price for name, price in prices.items()) / 1e6
    return {"peak_usd": round(peak, 6), "off_peak_usd": round(peak * OFF_PEAK_FACTOR, 6),
            "priced_tokens": tokens, "pricing_model": model,
            "prices_usd_per_million": dict(prices), "source": "docs/RESEARCH.md section 5"}


def correctness_distribution(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """How many judged answers got each correctness score 0-4."""
    scores = Counter(record["correctness"]["correctness"] for record in records
                     if record.get("correctness") is not None)
    return {str(score): scores[score] for score in JUDGE_SCORES}


def _counts(mapping: Mapping[str, Any] | None) -> str:
    return ", ".join(f"{key} {fmt(value, 1)}" for key, value in (mapping or {}).items()) or "n/a"


def generation_table(generation: Mapping[str, Any], distribution: Mapping[str, int]) -> str:
    g = generation
    rows = [
        ("Exact match", fmt(g["exact_match"])),
        ("Token F1", fmt(g["token_f1"])),
        ("CUAD Jaccard match", fmt(g["cuad_jaccard_match"])),
        ("Semantic similarity", fmt(g["semantic_similarity"])),
        ("Contextual recall", fmt(g["contextual_recall"])),
        ("Contextual precision", fmt(g["contextual_precision"])),
        ("Correctness mean (0-4)", f"{fmt(g['correctness_mean'], 2)} (judged "
                                   f"{g['n_correctness_judged']}, failed "
                                   f"{g['n_correctness_failed']})"),
        ("Correctness labels", _counts(g["correctness_labels"])),
        ("Correctness scores", _counts(distribution)),
        ("Faithfulness mean (0-4)", f"{fmt(g['faithfulness_mean'], 2)} (judged "
                                    f"{g['n_faithfulness_judged']}, failed "
                                    f"{g['n_faithfulness_failed']})"),
        ("Hallucination rate", fmt(g["hallucination_rate"])),
        ("Abstention accuracy", fmt(g["abstention_accuracy"])),
        ("False abstention rate", fmt(g["false_abstention_rate"])),
        ("Invalid citation rate", fmt(g["invalid_citation_rate"])),
        ("Generation failure rate", fmt(g["generation_failure_rate"])),
        ("Answer outcomes", _counts(g["answer_outcomes"])),
    ]
    return markdown_table(["Generation metric", "Value"], [list(row) for row in rows])


def usage_lines(llm_usage: Mapping[str, Any], cost: Mapping[str, Any] | None,
                model: str) -> list[str]:
    totals = llm_usage["usage_totals"]
    cache = ", ".join(f"{role} {fmt(stats and stats['hits'])} hits / "
                      f"{fmt(stats and stats['misses'])} misses"
                      for role, stats in llm_usage["cache"].items())
    lines = [f"LLM usage (billed calls this run): {_counts(totals)}", f"LLM cache: {cache}"]
    if cost is not None:
        lines.append(f"Estimated cost at {cost['pricing_model']} prices ({cost['source']}): "
                     f"${cost['peak_usd']:.4f} peak, ${cost['off_peak_usd']:.4f} off-peak")
    elif model not in PRICES_USD_PER_MILLION:
        lines.append(f"Estimated cost: n/a (no verified price for {model!r})")
    return lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLIT_CHOICES, default=None,
                        help="query split (default: evaluation.split); test/all need --final")
    parser.add_argument("--sample", type=positive_int, default=None,
                        help="queries to sample (default: evaluation.generation.sample_size)")
    parser.add_argument("--include-unanswerable-fraction", type=_fraction, default=None,
                        metavar="F", help="share of unanswerable queries in the sample, in "
                        "[0, 1) (default: evaluation.generation.include_unanswerable_fraction)")
    parser.add_argument("--judge", type=str2bool, default=None, metavar="true|false",
                        help="run the LLM judges (default: evaluation.generation.judge)")
    parser.add_argument("--scope", choices=SCOPES, default=None,
                        help="global (main) or contract (diagnostic; default: evaluation.scope)")
    parser.add_argument("--query-style", choices=QUERY_STYLES, default=None,
                        help="question wording (default: evaluation.query_style)")
    parser.add_argument("--collection", default=None,
                        help="Qdrant collection (default: <qdrant.collection_prefix>_clause)")
    add_rerank_cache_argument(parser)
    parser.add_argument("--final", action="store_true",
                        help="allow the held-out test split (the single final run)")
    return parser.parse_args(argv)


def _fraction(value: str) -> float:
    number = float(value)
    if not 0.0 <= number < 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1), got {value}")
    return number


def run(cfg: Mapping[str, Any], args: argparse.Namespace) -> Path:
    """Evaluate RAG, write the run and print its summary; returns the metrics file path."""
    evaluation, retrieval = cfg["evaluation"], cfg["retrieval"]
    gen_eval = evaluation["generation"]
    split = choice(args.split or evaluation["split"], SPLIT_CHOICES, "split")
    check_final(split, args.final)
    require_api_key(cfg)
    scope = choice(args.scope or evaluation["scope"], SCOPES, "scope")
    query_style = choice(args.query_style or evaluation["query_style"], QUERY_STYLES,
                         "query_style")
    sample = args.sample if args.sample is not None else gen_eval["sample_size"]
    fraction = (gen_eval["include_unanswerable_fraction"]
                if args.include_unanswerable_fraction is None
                else args.include_unanswerable_fraction)
    judge_on = gen_eval["judge"] if args.judge is None else args.judge
    strategy = factory.strategy_for(cfg)
    collection = args.collection or collection_name(cfg)
    mode, use_reranker = retrieval["mode"], retrieval["use_reranker"]
    ks = sorted(evaluation["ks"])
    model = cfg["generation"]["model"]
    if model not in PRICES_USD_PER_MILLION:
        logger.warning("no verified price for generation.model %r (priced: %s); the cost "
                       "estimate is omitted", model, ", ".join(PRICES_USD_PER_MILLION))

    queries, relevance = load_eval_inputs(cfg, strategy)
    client = connect_qdrant(cfg)
    points = check_collection(cfg, client, collection, strategy)
    embedder = factory.build_embedder(cfg)
    reranker = factory.build_reranker(cfg, cached=args.rerank_cache) if use_reranker else None
    retriever = factory.build_retriever(cfg, strategy, collection, with_reranker=use_reranker,
                                        embedder=embedder, client=client, reranker=reranker)
    inner = factory.build_llm(cfg, cached=False)   # one client: usage totals cover both roles
    generator = factory.build_generator(cfg, inner=inner)
    judge = factory.build_judge(cfg, inner=inner) if judge_on else None
    evaluator = RAGEvaluator(TimedRetriever(retriever, ModelWarmUp(embedder, reranker)),
                             generator, judge,
                             embedder if gen_eval["semantic_similarity"] else None, ks=ks,
                             retrieval_depth=max(evaluation["retrieval_depth"], max(ks)),
                             mode=mode, use_reranker=use_reranker)
    cache_before = rerank_cache_counts(reranker)
    with model_errors(), llm_errors():
        records, metrics = evaluator.evaluate(
            queries, relevance, scope, query_style, sample_size=sample,
            include_unanswerable_fraction=fraction, seed=cfg["project"]["seed"],
            split=split_filter(split))
    if not records:
        raise ScriptError(f"no queries to evaluate in split {split!r} "
                          f"(counts: {metrics['counts']})")

    cost = estimate_cost_usd(metrics["llm_usage"]["usage_totals"], model)
    distribution = correctness_distribution(records)
    name = run_name("rag", mode, "rerank" if use_reranker else "norerank", scope, split,
                    query_style, strategy, f"n{sample or 'all'}")
    extra = {"script": "evaluate_rag", "final": args.final, "split": split,
             "collection": collection, "points_in_collection": points, "sample": sample,
             "include_unanswerable_fraction": fraction, "judge": judge_on,
             "correctness_score_distribution": distribution, "estimated_cost_usd": cost,
             "rerank_cache": rerank_cache_summary(reranker, cache_before, records)}
    path = write_run(name, cfg, records, metrics, extra=extra)

    counts = metrics["counts"]
    print(f"RAG: mode={mode} reranker={fmt(use_reranker)} scope={scope} split={split} "
          f"query_style={query_style} strategy={strategy} collection={collection} "
          f"({points} points) generator={model} judge={fmt(judge_on)}"
          f"{' FINAL' if args.final else ''}")
    print(f"Queries: {counts['n_evaluated']} evaluated ({counts['n_answerable']} answerable, "
          f"{counts['n_unanswerable']} unanswerable) sampled from "
          f"{counts['n_answerable_available']} answerable and "
          f"{counts['n_unanswerable_available']} unanswerable in split\n")
    print(generation_table(metrics["generation"], distribution) + "\n")
    print("Retrieval (answerable queries):\n" + retrieval_table(metrics) + "\n")
    print(latency_table(metrics) + "\n")
    note = untimed_note(extra["rerank_cache"], len(records))
    print("\n".join([*([note] if note else []),
                     *usage_lines(metrics["llm_usage"], cost, model)]))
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

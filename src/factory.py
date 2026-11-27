"""Build real pipeline components and load processed artifacts from a loaded config.

Every function takes the dict returned by ``src.config.load_config()``. Heavy libraries
(torch, transformers, qdrant-client, openai) are imported inside the builders and model
weights load lazily on first use, so importing this module is cheap and loads no model.
Relative config paths are resolved against the project root (``src.config.resolve_path``).
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config import collection_name, resolve_path
from src.data.schemas import (
    CHUNKING_STRATEGY,
    AnnotationRecord,
    BenchmarkQuery,
    Chunk,
    ChunkingStrategy,
    ChunkRelevance,
    ContractDocument,
    Split,
)
from src.generation.llm_client import LLMClient
from src.utils.hashing import file_sha256
from src.utils.io import read_json, read_jsonl, write_json

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from src.chunking.chunk_utils import HFTokenCounter, TokenCounter
    from src.chunking.clause_chunker import ClauseChunker
    from src.data.normalizer import TextNormalizer
    from src.embeddings.bge_m3 import BGEM3Embedder
    from src.embeddings.embedding_cache import EmbeddingCache
    from src.evaluation.llm_judge import LLMJudge
    from src.generation.answer_generator import AnswerGenerator
    from src.retrieval.hybrid_retriever import HybridRetriever, QueryEmbedder, Reranker
    from src.retrieval.reranker import CrossEncoderReranker
    from src.utils.logging import QueryLogger

# Clause-aware chunking is the only strategy; the name is kept for provenance.
STRATEGIES: tuple[ChunkingStrategy, ...] = (CHUNKING_STRATEGY,)
# Files whose sha256 a strategy's manifest records (see write_manifest / check_manifest).
MANIFEST_ROLES: tuple[str, ...] = ("contracts", "queries", "chunks", "relevance")


# --------------------------------------------------------------------------- #
# Processed artifacts
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class ProcessedPaths:
    """Locations of the files written by ``scripts/prepare_data.py`` (and the vector cache)."""

    root: Path
    contracts: Path
    annotations: Path
    queries: Path
    splits: Path
    stats: Path
    embeddings_dir: Path

    def chunks(self, strategy: str) -> Path:
        return self.root / "chunks" / f"chunks_{_check_strategy(strategy)}.jsonl"

    def relevance(self, strategy: str) -> Path:
        return self.root / "evaluation" / f"relevance_{_check_strategy(strategy)}.jsonl"

    def manifest(self, strategy: str) -> Path:
        return self.root / f"manifest_{_check_strategy(strategy)}.json"

    def built_from(self, strategy: str) -> dict[str, Path]:
        """``MANIFEST_ROLES`` -> file, for one strategy."""
        return {"contracts": self.contracts, "queries": self.queries,
                "chunks": self.chunks(strategy), "relevance": self.relevance(strategy)}


def processed_paths(cfg: Mapping[str, Any]) -> ProcessedPaths:
    """Artifact paths under ``paths.processed_dir``."""
    root = resolve_path(cfg["paths"]["processed_dir"])
    evaluation = root / "evaluation"
    return ProcessedPaths(
        root=root,
        contracts=root / "contracts" / "contracts.jsonl",
        annotations=evaluation / "annotations.jsonl",
        queries=evaluation / "queries.jsonl",
        splits=evaluation / "splits.json",
        stats=root / "stats.json",
        embeddings_dir=root / "embeddings",
    )


def strategy_for(cfg: Mapping[str, Any], strategy: str | None = None) -> ChunkingStrategy:
    """The chunking strategy (always ``CHUNKING_STRATEGY``); ValueError if unknown."""
    return _check_strategy(strategy or CHUNKING_STRATEGY)


def _check_strategy(strategy: str) -> ChunkingStrategy:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown chunking strategy {strategy!r}; expected one of {STRATEGIES}")
    return strategy  # type: ignore[return-value]


def _require(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/prepare_data.py first")
    return path


def write_manifest(cfg: Mapping[str, Any], strategy: str) -> Path:
    """Record the sha256 of the contracts, queries, chunks and relevance files of ``strategy``.

    prepare_data writes it after those files. The chunk and relevance loaders refuse files that
    no longer match it, e.g. when a later run rebuilt the contracts for the other strategy only.
    """
    paths = processed_paths(cfg)
    files = paths.built_from(strategy)
    return write_json(paths.manifest(strategy), {
        "strategy": strategy,
        "sha256": {role: file_sha256(_require(path)) for role, path in files.items()},
    })


def check_manifest(cfg: Mapping[str, Any], strategy: str,
                   roles: Iterable[str] = MANIFEST_ROLES) -> None:
    """ValueError unless ``manifest_<strategy>.json`` records the current bytes of ``roles``.

    FileNotFoundError when the manifest or one of the files is missing.
    """
    paths = processed_paths(cfg)
    manifest = _require(paths.manifest(strategy))
    recorded = read_json(manifest).get("sha256", {})
    files = paths.built_from(strategy)
    changed = [files[role].name for role in roles
               if recorded.get(role) != file_sha256(_require(files[role]))]
    if changed:
        raise ValueError(
            f"{strategy} chunks/relevance do not match the current {', '.join(changed)} "
            f"({manifest.name}); they come from another or an interrupted prepare_data run: "
            f"rerun scripts/prepare_data.py")


def load_contracts(cfg: Mapping[str, Any]) -> list[ContractDocument]:
    """Processed, annotation-free contracts in CUAD order."""
    return read_jsonl(_require(processed_paths(cfg).contracts), ContractDocument)


def load_chunks(cfg: Mapping[str, Any], strategy: str | None = None) -> list[Chunk]:
    """Chunks of one strategy in document order.

    ValueError if the file mixes strategies or was not built from the current contracts.
    """
    strategy = strategy_for(cfg, strategy)
    path = _require(processed_paths(cfg).chunks(strategy))
    check_manifest(cfg, strategy, roles=("contracts", "chunks"))
    chunks = read_jsonl(path, Chunk)
    wrong = {c.chunking_strategy for c in chunks} - {strategy}
    if wrong:
        raise ValueError(f"chunks_{strategy}.jsonl contains chunks of strategy {sorted(wrong)}")
    return chunks


def load_queries(cfg: Mapping[str, Any], split: Split | None = None) -> list[BenchmarkQuery]:
    """Benchmark queries (evaluation side), optionally restricted to one split."""
    queries = read_jsonl(_require(processed_paths(cfg).queries), BenchmarkQuery)
    return [q for q in queries if split is None or q.split == split]


def load_annotation_records(cfg: Mapping[str, Any]) -> list[AnnotationRecord]:
    """Annotation spans (evaluation side only; never pass them to retrieval or generation)."""
    return read_jsonl(_require(processed_paths(cfg).annotations), AnnotationRecord)


def load_relevance(cfg: Mapping[str, Any],
                   strategy: str | None = None) -> dict[str, ChunkRelevance]:
    """``{query_id: ChunkRelevance}`` for one chunking strategy.

    ValueError on a bad row or when the file, its chunks, the contracts or the queries changed
    since prepare_data built them together (manifest check).
    """
    strategy = strategy_for(cfg, strategy)
    path = _require(processed_paths(cfg).relevance(strategy))
    check_manifest(cfg, strategy)
    rows = read_jsonl(path, ChunkRelevance)
    relevance: dict[str, ChunkRelevance] = {}
    for row in rows:
        if row.chunking_strategy != strategy:
            raise ValueError(f"relevance_{strategy}.jsonl has a {row.chunking_strategy!r} row")
        if row.query_id in relevance:
            raise ValueError(f"duplicate query_id {row.query_id!r} in relevance_{strategy}.jsonl")
        relevance[row.query_id] = row
    return relevance


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #

def build_normalizer(cfg: Mapping[str, Any]) -> TextNormalizer:
    from src.data.normalizer import TextNormalizer

    return TextNormalizer(**cfg["normalization"])


def build_token_counter(cfg: Mapping[str, Any]) -> HFTokenCounter:
    """Tokenizer-backed counter for ``chunking.tokenizer`` (tokenizer loads on first use)."""
    from src.chunking.chunk_utils import HFTokenCounter

    return HFTokenCounter(cfg["chunking"]["tokenizer"])


def build_chunker(cfg: Mapping[str, Any], strategy: str | None = None,
                  counter: TokenCounter | None = None) -> ClauseChunker:
    """Clause-aware chunker with the configured sizes (``counter`` defaults to HF)."""
    strategy_for(cfg, strategy)
    counter = counter if counter is not None else build_token_counter(cfg)
    chunking = cfg["chunking"]
    from src.chunking.clause_chunker import ClauseChunker

    return ClauseChunker(counter, target_tokens=chunking["target_tokens"],
                         max_tokens=chunking["max_tokens"],
                         overlap_tokens=chunking["overlap_tokens"],
                         min_tokens=chunking["min_tokens"])


# --------------------------------------------------------------------------- #
# Embedding, vector store, retrieval
# --------------------------------------------------------------------------- #

def build_embedder(cfg: Mapping[str, Any]) -> BGEM3Embedder:
    from src.embeddings.bge_m3 import BGEM3Embedder

    emb = cfg["embedding"]
    return BGEM3Embedder(model_name=emb["model"], device=emb["device"],
                         use_fp16=emb["use_fp16"], batch_size=emb["batch_size"],
                         max_length_passage=emb["max_length_passage"],
                         max_length_query=emb["max_length_query"])


def build_embedding_cache(cfg: Mapping[str, Any], strategy: str | None = None,
                          fingerprint: Mapping[str, Any] | None = None) -> EmbeddingCache:
    """Vector cache under ``<processed_dir>/embeddings``; pass ``embedder.fingerprint``.

    Raises ValueError when the existing cache directory was built with another fingerprint.
    """
    from src.embeddings.embedding_cache import EmbeddingCache

    return EmbeddingCache(root=processed_paths(cfg).embeddings_dir,
                          model_name=cfg["embedding"]["model"],
                          strategy=strategy_for(cfg, strategy), fingerprint=fingerprint)


def build_qdrant(cfg: Mapping[str, Any]) -> QdrantClient:
    from src.vectorstore.qdrant_client import get_client

    return get_client(cfg["qdrant"]["url"], cfg["qdrant"].get("api_key"))


def build_reranker(cfg: Mapping[str, Any], cached: bool = True) -> CrossEncoderReranker:
    """Cross-encoder with the index's contextual header; scores cached under
    ``reranker.cache_dir`` unless ``cached`` is False (one writer process per cache)."""
    from src.retrieval.reranker import CrossEncoderReranker, RerankCache

    rr = cfg["reranker"]
    return CrossEncoderReranker(
        model_name=rr["model"], device=rr["device"], max_length=rr["max_length"],
        batch_size=rr["batch_size"], use_fp16=rr["use_fp16"],
        query_max_fraction=rr["query_max_fraction"],
        contextual_header=cfg["indexing"]["contextual_header"],
        cache=RerankCache(resolve_path(rr["cache_dir"])) if cached else None,
    )


def build_query_logger(cfg: Mapping[str, Any]) -> QueryLogger | None:
    """JSONL query logger at ``logging.query_log_path``; None when ``log_queries`` is off."""
    from src.utils.logging import QueryLogger

    log_cfg = cfg.get("logging", {})
    if not log_cfg.get("log_queries"):
        return None
    return QueryLogger(resolve_path(log_cfg["query_log_path"]))


def build_retriever(cfg: Mapping[str, Any], strategy: str | None = None,
                    collection: str | None = None, with_reranker: bool = True,
                    query_logger: QueryLogger | None = None, *,
                    embedder: QueryEmbedder | None = None,
                    client: QdrantClient | None = None,
                    reranker: Reranker | None = None) -> HybridRetriever:
    """HybridRetriever over ``collection`` (default ``collection_name(cfg)``).

    ``embedder``, ``client`` and ``reranker`` are built from the config unless given (e.g. to
    share one embedder). Without a reranker, callers must pass ``use_reranker=False``.
    """
    from src.retrieval.hybrid_retriever import HybridRetriever

    if with_reranker and reranker is None:
        reranker = build_reranker(cfg)
    qdrant = cfg["qdrant"]
    return HybridRetriever(
        embedder=embedder if embedder is not None else build_embedder(cfg),
        client=client if client is not None else build_qdrant(cfg),
        collection=collection or collection_name(cfg),
        reranker=reranker if with_reranker else None,
        retrieval_cfg=dict(cfg["retrieval"]),
        dense_name=qdrant["dense_vector_name"],
        sparse_name=qdrant["sparse_vector_name"],
        query_logger=query_logger,
    )


# --------------------------------------------------------------------------- #
# Generation and judging
# --------------------------------------------------------------------------- #

def answer_payload_ok(parsed: dict) -> bool:
    """Cache validator for generator responses: no schema problem AnswerGenerator reports
    (string ``answer``, ``supported`` readable by ``parse_bool``). Never raises."""
    from src.generation.answer_generator import _schema_problems

    return not _schema_problems(parsed)


def correctness_payload_ok(parsed: dict) -> bool:
    """Cache validator for correctness-judge responses: a usable ``correctness`` score."""
    from src.evaluation.llm_judge import parse_score

    return isinstance(parsed, dict) and parse_score(parsed.get("correctness")) is not None


def faithfulness_payload_ok(parsed: dict) -> bool:
    """Cache validator for faithfulness-judge responses: a usable ``faithfulness`` score."""
    from src.evaluation.llm_judge import parse_score

    return isinstance(parsed, dict) and parse_score(parsed.get("faithfulness")) is not None


class PromptRoutedLLMClient(LLMClient):
    """Sends each request to the client registered for its system prompt.

    Lets every judge prompt have a CachedLLMClient with its own validator. ``inner`` is the
    client the routes share, ``usage_totals`` is forwarded from it, and ``stats`` sums the
    routes' cache hits and misses. An unregistered system prompt raises ValueError.
    """

    def __init__(self, routes: Mapping[str, LLMClient], inner: LLMClient) -> None:
        self.routes = dict(routes)
        self.inner = inner

    @property
    def model(self) -> str:
        return self.inner.model

    @property
    def usage_totals(self) -> dict[str, Any] | None:
        return getattr(self.inner, "usage_totals", None)

    @property
    def stats(self) -> dict[str, int]:
        totals = {"hits": 0, "misses": 0}
        for route in self.routes.values():
            for name, value in (getattr(route, "stats", None) or {}).items():
                totals[name] = totals.get(name, 0) + value
        return totals

    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]:
        route = self.routes.get(system)
        if route is None:
            raise ValueError("no LLM client is registered for this system prompt")
        return route.chat_json(system, user, temperature=temperature, max_tokens=max_tokens)


def build_llm(cfg: Mapping[str, Any], cached: bool = True, *, inner: LLMClient | None = None,
              validate: Callable[[dict], bool] | None = None,
              refresh: bool = False) -> LLMClient:
    """DeepSeek client from ``generation.*``, wrapped in the on-disk response cache.

    ``inner`` reuses an existing client (e.g. one DeepSeekClient shared by the generator and
    judge caches so ``usage_totals`` covers both). A missing API key raises
    MissingAPIKeyError on the first uncached call, not here.
    """
    from src.generation.deepseek_client import DeepSeekClient
    from src.generation.llm_cache import CachedLLMClient

    gen = cfg["generation"]
    client = inner if inner is not None else DeepSeekClient.from_config(gen)
    if not cached:
        return client
    return CachedLLMClient(client, resolve_path(gen["cache_dir"]), refresh=refresh,
                           validate=validate)


def build_generator(cfg: Mapping[str, Any], llm: LLMClient | None = None, *,
                    inner: LLMClient | None = None) -> AnswerGenerator:
    """AnswerGenerator with ``generation.*`` settings.

    ``llm`` is used as-is; otherwise a cached client (answer validator) wraps ``inner`` or a
    new DeepSeekClient.
    """
    from src.generation.answer_generator import AnswerGenerator

    gen = cfg["generation"]
    llm = llm if llm is not None else build_llm(cfg, inner=inner, validate=answer_payload_ok)
    return AnswerGenerator(llm, max_context_chunks=gen["context_chunks"],
                           temperature=gen["temperature"], max_tokens=gen["max_tokens"])


def build_judge(cfg: Mapping[str, Any], llm: LLMClient | None = None, *,
                inner: LLMClient | None = None) -> LLMJudge:
    """LLMJudge with ``generation.judge_max_tokens``.

    ``llm`` is used as-is. Otherwise a PromptRoutedLLMClient gives the correctness and the
    faithfulness prompt each a cached client (same ``inner`` or new DeepSeekClient, same cache
    directory) that only caches a response carrying that prompt's score.
    """
    from src.evaluation.llm_judge import (
        CORRECTNESS_JUDGE_PROMPT,
        FAITHFULNESS_JUDGE_PROMPT,
        LLMJudge,
    )

    if llm is None:
        client = build_llm(cfg, cached=False, inner=inner)
        llm = PromptRoutedLLMClient({
            CORRECTNESS_JUDGE_PROMPT: build_llm(cfg, inner=client,
                                                validate=correctness_payload_ok),
            FAITHFULNESS_JUDGE_PROMPT: build_llm(cfg, inner=client,
                                                 validate=faithfulness_payload_ok),
        }, inner=client)
    return LLMJudge(llm, max_tokens=cfg["generation"]["judge_max_tokens"])

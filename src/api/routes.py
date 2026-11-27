"""HTTP routes: health, global retrieval and grounded question answering (spec section 8).

There are no evaluation endpoints; benchmark runs are CLI-only. /retrieve and /ask are sync
functions, so FastAPI runs them in its shared threadpool. Query embedding and reranking run
under one lock: concurrent first requests cannot load the model weights twice, and the models
never run in parallel on a 16 GB machine. DeepSeek calls happen outside the lock. Requests
queued on that lock occupy threadpool workers, so /health is async and probes Qdrant on its
own small thread limiter: a liveness check never waits behind inference.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated, Any, Protocol

import anyio
import anyio.to_thread
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError

from src.api.schemas import (
    AskRequest,
    AskResponse,
    ChunkOut,
    HealthResponse,
    RetrieveRequest,
    RetrieveResponse,
    SourceOut,
)
from src.data.schemas import GeneratedAnswer, RetrievalMode, RetrievalResult, RetrievedChunk
from src.generation.llm_client import LLMError, MissingAPIKeyError
from src.utils.logging import QueryLogger
from src.utils.run_meta import utc_timestamp

logger = logging.getLogger(__name__)

MISSING_KEY_MESSAGE = ("DeepSeek API key is not configured: set DEEPSEEK_API_KEY in .env "
                       "(see .env.example) and restart the server. POST /retrieve works "
                       "without it.")
_TRACE_LISTS = ("chunks", "dense_results", "sparse_results", "rrf_results", "reranked_results")
_MAX_DETAIL_CHARS = 300
HEALTH_THREADS = 2


class Retriever(Protocol):
    reranker: object | None

    def retrieve(self, question: str, mode: RetrievalMode = "hybrid", use_reranker: bool = True,
                 top_k: int | None = None,
                 document_id: str | None = None) -> RetrievalResult: ...


class Generator(Protocol):
    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer: ...


class VectorStore(Protocol):
    def collection_exists(self, collection_name: str) -> bool: ...

    def count(self, collection_name: str, exact: bool = True) -> Any: ...


class LLMUpstreamError(RuntimeError):
    """The LLM call failed for a reason other than the key or account (answered with 502)."""


@dataclass
class Components:
    """Everything the routes use, built once per app (``src.api.main.build_components``)."""

    cfg: Mapping[str, Any]
    retriever: Retriever
    generator: Generator
    qdrant: VectorStore
    collection: str
    query_logger: QueryLogger | None = None
    model_lock: threading.Lock = field(default_factory=threading.Lock)
    health_limiter: anyio.CapacityLimiter = field(
        default_factory=partial(anyio.CapacityLimiter, HEALTH_THREADS))


async def get_components(request: Request) -> Components:
    """Async (no I/O), so resolving it takes no threadpool worker."""
    components = getattr(request.app.state, "components", None)
    if components is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "service components are not initialised")
    return components


ComponentsDep = Annotated[Components, Depends(get_components)]
router = APIRouter()


@router.get("/health", response_model=HealthResponse,
            responses={503: {"model": HealthResponse, "description": "degraded"}})
async def health(response: Response, components: ComponentsDep) -> HealthResponse:
    """Qdrant reachability and the collection's point count. Never touches the models.

    The blocking Qdrant calls run on ``components.health_limiter``, not the shared threadpool
    that requests waiting for the models occupy.
    """
    reachable, points, detail = await anyio.to_thread.run_sync(
        _probe_qdrant, components, limiter=components.health_limiter)
    healthy = reachable and bool(points)
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    cfg = components.cfg
    return HealthResponse(
        status="ok" if healthy else "degraded",
        qdrant="reachable" if reachable else "unreachable",
        collection=components.collection,
        points=points,
        models={
            "embedding": cfg["embedding"]["model"],
            "reranker": (cfg["reranker"]["model"]
                         if components.retriever.reranker is not None else None),
            "llm": cfg["generation"]["model"],
        },
        llm_api_key_configured=_api_key_configured(cfg),
        detail=detail,
    )


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(body: RetrieveRequest, components: ComponentsDep) -> RetrieveResponse:
    """Global hybrid retrieval over every indexed contract (no document filter)."""
    started = time.perf_counter()
    defaults = components.cfg["retrieval"]
    top_k = _resolve_top_k(body.top_k, defaults["rerank_top_k"], components.cfg)
    use_reranker = defaults["use_reranker"] if body.use_reranker is None else body.use_reranker
    result = _run_retrieval(components, body.question, body.mode or defaults["mode"],
                            use_reranker, top_k)
    latency = _latency(result, started)
    _log_query(components, "/retrieve", top_k, result, latency)
    return RetrieveResponse(
        question=body.question, mode=result.mode, reranked=result.reranked,
        chunks=[ChunkOut(rank=rank, **chunk.model_dump())
                for rank, chunk in enumerate(result.chunks, start=1)],
        latency_ms=latency,
    )


@router.post("/ask", response_model=AskResponse,
             responses={502: {"description": "the LLM call failed"},
                        503: {"description": "DeepSeek key missing or account unusable"}})
def ask(body: AskRequest, components: ComponentsDep) -> AskResponse:
    """Retrieve (configured mode and reranker), then answer from those chunks with the LLM."""
    cfg = components.cfg
    top_k = _resolve_top_k(body.top_k, cfg["generation"]["context_chunks"], cfg)
    if not _api_key_configured(cfg):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, MISSING_KEY_MESSAGE)
    started = time.perf_counter()
    defaults = cfg["retrieval"]
    result = _run_retrieval(components, body.question, defaults["mode"],
                            defaults["use_reranker"], top_k)
    generation_started = time.perf_counter()
    try:
        answer = components.generator.generate(body.question, result.chunks)
    except MissingAPIKeyError as exc:  # includes DeepSeekAccountError (HTTP 401/402/403)
        _log_query(components, "/ask", top_k, result, _latency(result, started),
                   error=str(exc))
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            f"DeepSeek is not usable: {exc}") from None
    except (LLMError, LLMUpstreamError) as exc:
        _log_query(components, "/ask", top_k, result, _latency(result, started),
                   error=str(exc))
        raise HTTPException(status.HTTP_502_BAD_GATEWAY,
                            f"LLM call failed: {_short(exc)}") from None
    latency = _latency(result, started, generation=_ms_since(generation_started))
    by_id = {chunk.chunk_id: chunk for chunk in result.chunks}
    sources = [SourceOut(**by_id[chunk_id].model_dump())
               for chunk_id in answer.source_chunk_ids if chunk_id in by_id]
    _log_query(components, "/ask", top_k, result, latency, answer=answer)
    return AskResponse(
        answer=answer.answer, supported=answer.supported, sources=sources,
        document_ids=list(dict.fromkeys(source.document_id for source in sources)),
        invalid_source_ids=answer.invalid_source_ids, latency_ms=latency,
    )


def _probe_qdrant(components: Components) -> tuple[bool, int | None, str | None]:
    """(reachable, point count, reason when degraded) of the served collection."""
    collection = components.collection
    try:
        if not components.qdrant.collection_exists(collection):
            return True, None, (f"collection {collection!r} does not exist: "
                                "run scripts/build_index.py")
        points = int(components.qdrant.count(collection_name=collection, exact=True).count)
    except Exception as exc:  # any failure to reach Qdrant makes the service unusable
        return False, None, f"Qdrant is unreachable: {_short(exc)}"
    empty = f"collection {collection!r} is empty: run scripts/build_index.py"
    return True, points, empty if points == 0 else None


def _resolve_top_k(requested: int | None, default: int, cfg: Mapping[str, Any]) -> int:
    """The request's ``top_k``, or the configured ``default`` when omitted.

    An explicit value above ``retrieval.fused_top_k`` is rejected (422, in FastAPI's validation
    format): the retriever never has more candidates, so it would silently return fewer.
    """
    if requested is None:
        return default
    limit = int(cfg["retrieval"]["fused_top_k"])
    if requested > limit:
        raise RequestValidationError([{
            "type": "less_than_equal", "loc": ("body", "top_k"), "input": requested,
            "ctx": {"le": limit},
            "msg": f"Input should be less than or equal to {limit} (retrieval.fused_top_k, "
                   "the size of the candidate pool)",
        }])
    return requested


def _run_retrieval(components: Components, question: str, mode: RetrievalMode,
                   use_reranker: bool, top_k: int) -> RetrievalResult:
    if use_reranker and components.retriever.reranker is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "use_reranker=true but this server has no reranker configured")
    try:
        with components.model_lock:
            return components.retriever.retrieve(question, mode=mode, use_reranker=use_reranker,
                                                 top_k=top_k)
    except _vector_store_errors() as exc:  # evaluated only when an exception is raised
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            f"vector store unavailable ({_short(exc)}); see GET /health") from None


def _vector_store_errors() -> tuple[type[Exception], ...]:
    from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

    return ResponseHandlingException, UnexpectedResponse


def _latency(result: RetrievalResult, started: float, **extra: float) -> dict[str, float]:
    """Retriever stage timings, ``retrieval`` (retriever total), ``extra``, request ``total``."""
    stages = {name: value for name, value in result.latency_ms.items() if name != "total"}
    return {**stages, "retrieval": result.latency_ms.get("total", 0.0), **extra,
            "total": _ms_since(started)}


def _log_query(components: Components, endpoint: str, top_k: int, result: RetrievalResult,
               latency: Mapping[str, float], answer: GeneratedAnswer | None = None,
               error: str | None = None) -> None:
    """One JSONL trace per request: every stage's ids, scores and ranks (no chunk text)."""
    if components.query_logger is None:
        return
    exclude: dict[str, Any] = {name: {"__all__": {"text"}} for name in _TRACE_LISTS}
    record = {"timestamp": utc_timestamp(), "endpoint": endpoint,
              "collection": components.collection, "top_k": top_k,
              **result.model_dump(exclude={**exclude, "latency_ms": True}),
              "latency_ms": dict(latency)}
    if answer is not None:
        record.update(answer=answer.answer, supported=answer.supported,
                      source_chunk_ids=answer.source_chunk_ids,
                      invalid_source_ids=answer.invalid_source_ids,
                      parse_error=answer.parse_error, model=answer.model)
    if error is not None:
        record["error"] = error
    try:
        components.query_logger.log(record)
    except OSError as exc:  # a dev log must never fail the request
        logger.warning("could not write the query log: %s", exc)


def _api_key_configured(cfg: Mapping[str, Any]) -> bool:
    return bool((cfg["generation"].get("api_key") or "").strip())


def _short(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= _MAX_DETAIL_CHARS else text[:_MAX_DETAIL_CHARS] + "..."


def _ms_since(mark: float) -> float:
    return (time.perf_counter() - mark) * 1000.0

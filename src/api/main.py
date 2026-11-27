"""FastAPI application factory (plan section 10, spec section 8).

Serve with ``python scripts/run_server.py`` (uvicorn factory mode) or directly with
``uvicorn src.api.main:create_app --factory``. Importing this module builds nothing and loads
no model. It defaults ``HF_HUB_OFFLINE=1`` and ``DISABLE_SAFETENSORS_CONVERSION=1`` before any
Hugging Face library can be imported, so either way the served models come from the local
cache without contacting the Hub (set ``HF_HUB_OFFLINE=0`` explicitly to allow downloads).
The app's lifespan builds the components once at startup through ``src.factory``; the BGE-M3
and reranker weights then load lazily on the first request that needs them.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # huggingface_hub reads it once, at import
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from src import factory
from src.api.routes import Components, LLMUpstreamError, router
from src.config import deep_merge, load_config
from src.generation.llm_client import LLMClient, LLMError, MissingAPIKeyError


class PropagatingLLMClient(LLMClient):
    """Delegates to ``inner`` but re-raises LLM failures as LLMUpstreamError.

    AnswerGenerator records an LLMError as an unsupported answer, which is right for an
    evaluation run; the API reports it as 502 instead of claiming the context was
    insufficient. MissingAPIKeyError (and its account-error subclass) passes unchanged, so
    the generator re-raises it and the API answers 503.
    """

    def __init__(self, inner: LLMClient) -> None:
        self.inner = inner

    @property
    def model(self) -> str:
        return self.inner.model

    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]:
        try:
            return self.inner.chat_json(system, user, temperature=temperature,
                                        max_tokens=max_tokens)
        except MissingAPIKeyError:
            raise
        except LLMError as exc:
            raise LLMUpstreamError(str(exc)) from exc


def build_components(cfg: Mapping[str, Any]) -> Components:
    """Real components from the config; constructing them loads no model weights.

    The reranker writes no score cache (that cache allows one writer process, and evaluation
    runs own it). Generation keeps the on-disk LLM response cache. The query log is written
    by the routes (one record per request with the answer), so the retriever gets no logger.
    /ask's ``top_k`` (default ``generation.context_chunks``, at most ``retrieval.fused_top_k``)
    sets how many retrieved chunks the LLM sees, so the generator is built to accept up to
    ``retrieval.fused_top_k`` of them; temperature and max tokens come from ``cfg``.
    """
    logging.getLogger("httpx").setLevel(logging.WARNING)  # else one INFO line per Qdrant call
    qdrant = factory.build_qdrant(cfg)
    retriever = factory.build_retriever(cfg, client=qdrant,
                                        reranker=factory.build_reranker(cfg, cached=False))
    llm = PropagatingLLMClient(factory.build_llm(cfg, validate=factory.answer_payload_ok))
    capacity = {"generation": {"context_chunks": cfg["retrieval"]["fused_top_k"]}}
    generator = factory.build_generator(deep_merge(dict(cfg), capacity), llm=llm)
    return Components(cfg=cfg, retriever=retriever, generator=generator, qdrant=qdrant,
                      collection=retriever.collection,
                      query_logger=factory.build_query_logger(cfg))


def create_app(cfg: Mapping[str, Any] | None = None,
               components: Components | None = None) -> FastAPI:
    """The API app. ``components`` (tests) are used as given; otherwise they are built at
    startup from ``cfg`` (default ``load_config()``)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.components = (components if components is not None
                                else build_components(cfg if cfg is not None else load_config()))
        try:
            yield
        finally:
            app.state.components = None

    app = FastAPI(
        title="CUAD Hybrid RAG",
        version="0.1.0",
        description="Global hybrid retrieval (BGE-M3 dense + sparse, RRF, bge-reranker-v2-m3) "
                    "over CUAD contracts and grounded answers from DeepSeek.",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app

"""FastAPI service: routes, validation, error mapping, query logging and app wiring.

Every test injects fake (or in-memory) components: no model weights, no Qdrant server and
no DeepSeek call.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import anyio.to_thread
import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from src import factory
from src.api import main, routes
from src.api.routes import MISSING_KEY_MESSAGE, Components, LLMUpstreamError
from src.config import deep_merge, load_config
from src.data.schemas import GeneratedAnswer, RetrievalResult, RetrievedChunk
from src.generation.answer_generator import AnswerGenerator
from src.generation.deepseek_client import DeepSeekAccountError
from src.generation.llm_client import LLMClient, LLMError, MissingAPIKeyError
from src.generation.prompts import INSUFFICIENT_EVIDENCE_MESSAGE
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.io import read_jsonl
from src.utils.logging import QueryLogger
from tests.test_retrieval import COLLECTION, FakeEmbedder, FakeReranker, make_chunks, new_client

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC = "acme_supply_agreement_1a2b3c4d"
LATENCY_STAGES = {"embedding", "dense_search", "sparse_search", "fusion", "reranking",
                  "retrieval", "total"}
TRACE_LISTS = ("chunks", "dense_results", "sparse_results", "rrf_results", "reranked_results")


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #

def retrieved(n: int = 6) -> list[RetrievedChunk]:
    return [RetrievedChunk(
        chunk_id=f"{DOC}_chunk_{i:04d}", document_id=DOC, display_name="ACME Supply Agreement",
        chunk_index=i, section_title=f"Section {i}", text=f"clause text {i}", start_char=i * 100,
        end_char=i * 100 + 50, dense_score=0.9 - i / 10, dense_rank=i + 1, sparse_score=3.0 - i,
        sparse_rank=i + 1, rrf_score=0.03 - i / 1000, rrf_rank=i + 1, rerank_score=4.0 - i,
        rerank_rank=i + 1) for i in range(n)]


class FakeRetriever:
    """Returns the first ``top_k`` canned chunks and records every call."""

    collection = "cuad_clause"

    def __init__(self, chunks: list[RetrievedChunk] | None = None, reranker: object | None = "rr",
                 error: Exception | None = None) -> None:
        self.chunks = retrieved() if chunks is None else chunks
        self.reranker = reranker
        self.error = error
        self.calls: list[dict] = []

    def retrieve(self, question: str, mode: str = "hybrid", use_reranker: bool = True,
                 top_k: int | None = None, document_id: str | None = None) -> RetrievalResult:
        self.calls.append({"question": question, "mode": mode, "use_reranker": use_reranker,
                           "top_k": top_k, "document_id": document_id})
        if self.error is not None:
            raise self.error
        chunks = self.chunks[:top_k]
        return RetrievalResult(
            question=question, mode=mode, reranked=use_reranker, chunks=chunks,
            dense_results=self.chunks, sparse_results=self.chunks, rrf_results=self.chunks,
            reranked_results=chunks if use_reranker else [],
            latency_ms={"embedding": 1.0, "dense_search": 2.0, "sparse_search": 3.0,
                        "fusion": 0.5, "reranking": 4.0, "total": 10.5})


class FakeGenerator:
    def __init__(self, cite: list[str] | None = None, invalid: list[str] | None = None,
                 supported: bool = True, error: Exception | None = None) -> None:
        self.cite = cite or []
        self.invalid = invalid or []
        self.supported = supported
        self.error = error
        self.calls: list[tuple[str, list[str]]] = []

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> GeneratedAnswer:
        self.calls.append((question, [chunk.chunk_id for chunk in chunks]))
        if self.error is not None:
            raise self.error
        answer = "Delaware law governs." if self.supported else INSUFFICIENT_EVIDENCE_MESSAGE
        return GeneratedAnswer(question=question, answer=answer, supported=self.supported,
                               source_chunk_ids=self.cite, document_ids=[DOC] if self.cite else [],
                               invalid_source_ids=self.invalid, model="fake-llm")


class FakeQdrant:
    def __init__(self, points: int = 12, exists: bool = True,
                 error: Exception | None = None) -> None:
        self.points, self.exists, self.error = points, exists, error

    def collection_exists(self, collection_name: str) -> bool:
        if self.error is not None:
            raise self.error
        return self.exists

    def count(self, collection_name: str, exact: bool = True) -> SimpleNamespace:
        return SimpleNamespace(count=self.points)


class ScriptedLLM(LLMClient):
    """Cites the first chunk id offered in the prompt plus ``extra_ids``; or raises."""

    model = "scripted-llm"

    def __init__(self, extra_ids: tuple[str, ...] = (), error: Exception | None = None) -> None:
        self.extra_ids = list(extra_ids)
        self.error = error
        self.users: list[str] = []

    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]:
        self.users.append(user)
        if self.error is not None:
            raise self.error
        offered = re.findall(r"^chunk_id: (\S+)$", user, flags=re.MULTILINE)
        parsed = {"answer": "The laws of the State of Delaware govern.", "supported": True,
                  "source_chunk_ids": offered[:1] + self.extra_ids}
        return parsed, json.dumps(parsed)


class BrokenLogger:
    def log(self, record: dict) -> None:
        raise OSError("disk full")


@pytest.fixture
def cfg(monkeypatch) -> dict:
    """Project config without .env: the real DeepSeek key never enters these tests."""
    monkeypatch.setattr("src.config._load_dotenv", lambda: None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    return deep_merge(load_config(), {"generation": {"api_key": "test-key"}})


def make_components(base_cfg: dict, **overrides) -> Components:
    fields = {"cfg": base_cfg, "retriever": FakeRetriever(), "generator": FakeGenerator(),
              "qdrant": FakeQdrant(), "collection": "cuad_clause"}
    return Components(**{**fields, **overrides})


def client_for(components: Components, **kwargs) -> TestClient:
    return TestClient(main.create_app(components=components), **kwargs)


# --------------------------------------------------------------------------- #
# import and app wiring
# --------------------------------------------------------------------------- #

def test_importing_main_and_creating_the_app_loads_no_models():
    """Also: importing the app module defaults the offline HF settings (plain uvicorn too)."""
    code = ("import json, os, sys\nfrom src.api.main import create_app\ncreate_app()\n"
            "print(json.dumps({'modules': sorted(m for m in ('torch', 'transformers', "
            "'sentence_transformers', 'huggingface_hub', 'qdrant_client', 'openai') "
            "if m in sys.modules), 'env': [os.environ.get('HF_HUB_OFFLINE'), "
            "os.environ.get('DISABLE_SAFETENSORS_CONVERSION')]}))")
    env = {name: value for name, value in os.environ.items()
           if name not in ("HF_HUB_OFFLINE", "DISABLE_SAFETENSORS_CONVERSION")}
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True,
                         text=True, check=True, timeout=60, env=env)
    assert json.loads(out.stdout) == {"modules": [], "env": ["1", "1"]}

    explicit = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, text=True,
                              capture_output=True, check=True, timeout=60,
                              env={**env, "HF_HUB_OFFLINE": "0"})
    assert json.loads(explicit.stdout)["env"] == ["0", "1"]


def test_lifespan_builds_components_once_at_startup(cfg, monkeypatch):
    built: list[dict] = []
    components = make_components(cfg)
    monkeypatch.setattr(main, "build_components", lambda c: built.append(c) or components)
    monkeypatch.setattr(main, "load_config", lambda: cfg)
    app = main.create_app()
    assert built == []
    with TestClient(app) as api:
        assert built == [cfg]
        assert api.get("/health").status_code == 200
        assert api.post("/retrieve", json={"question": "governing law?"}).status_code == 200
    assert built == [cfg]
    assert app.state.components is None

    other = deep_merge(cfg, {"retrieval": {"mode": "dense"}})
    monkeypatch.setattr(main, "load_config", lambda: pytest.fail("cfg was given"))
    with TestClient(main.create_app(cfg=other)):
        assert built == [cfg, other]


def test_injected_components_are_used_without_building(cfg, monkeypatch):
    monkeypatch.setattr(main, "build_components", lambda c: pytest.fail("must not build"))
    components = make_components(cfg)
    app = main.create_app(components=components)
    with TestClient(app):
        assert app.state.components is components


def test_requests_before_startup_get_503(cfg):
    api = client_for(make_components(cfg))  # no `with`: the lifespan never ran
    response = api.get("/health")
    assert response.status_code == 503
    assert "not initialised" in response.json()["detail"]


def test_only_health_retrieve_and_ask_routes(cfg):
    endpoints = {"/health", "/retrieve", "/ask"}
    assert {route.path for route in routes.router.routes} == endpoints
    assert set(main.create_app(components=make_components(cfg)).openapi()["paths"]) == endpoints


def test_build_components_wiring(cfg, monkeypatch):
    calls: dict[str, dict] = {}
    qdrant, reranker, query_logger, inner_llm = FakeQdrant(), object(), object(), ScriptedLLM()

    def build_reranker(c, cached=True):
        calls["reranker"] = {"cached": cached}
        return reranker

    def build_retriever(c, strategy=None, collection=None, with_reranker=True,
                        query_logger=None, *, embedder=None, client=None, reranker=None):
        calls["retriever"] = {"client": client, "reranker": reranker, "embedder": embedder,
                              "query_logger": query_logger, "with_reranker": with_reranker}
        return FakeRetriever(reranker=reranker)

    def build_llm(c, cached=True, *, inner=None, validate=None, refresh=False):
        calls["llm"] = {"cached": cached, "inner": inner, "validate": validate,
                        "refresh": refresh}
        return inner_llm

    monkeypatch.setattr(factory, "build_qdrant", lambda c: qdrant)
    monkeypatch.setattr(factory, "build_reranker", build_reranker)
    monkeypatch.setattr(factory, "build_retriever", build_retriever)
    monkeypatch.setattr(factory, "build_llm", build_llm)
    monkeypatch.setattr(factory, "build_query_logger", lambda c: query_logger)
    components = main.build_components(cfg)

    assert calls["reranker"] == {"cached": False}
    assert calls["retriever"] == {"client": qdrant, "reranker": reranker, "embedder": None,
                                  "query_logger": None, "with_reranker": True}
    assert calls["llm"] == {"cached": True, "inner": None,
                            "validate": factory.answer_payload_ok, "refresh": False}
    assert components.cfg is cfg and components.qdrant is qdrant
    assert components.query_logger is query_logger
    assert components.collection == FakeRetriever.collection
    generator = components.generator
    assert isinstance(generator, AnswerGenerator)
    assert isinstance(generator.llm, main.PropagatingLLMClient)
    assert generator.llm.inner is inner_llm
    # accepts every chunk /ask may request; the per-request default is generation.context_chunks
    assert generator.max_context_chunks == cfg["retrieval"]["fused_top_k"] == 20
    assert generator.temperature == cfg["generation"]["temperature"]
    assert generator.max_tokens == cfg["generation"]["max_tokens"]
    assert cfg["generation"]["context_chunks"] == 5  # the caller's config is not mutated

    tuned = deep_merge(cfg, {"retrieval": {"fused_top_k": 8}})
    assert main.build_components(tuned).generator.max_context_chunks == 8


def test_propagating_llm_client():
    ok = ScriptedLLM()
    wrapped = main.PropagatingLLMClient(ok)
    assert wrapped.model == "scripted-llm"
    parsed, raw = wrapped.chat_json("system", "chunk_id: c1\n", temperature=0.0, max_tokens=5)
    assert parsed["source_chunk_ids"] == ["c1"] and json.loads(raw) == parsed

    failure = LLMError("truncated JSON: finish_reason='length'")
    with pytest.raises(LLMUpstreamError, match="truncated JSON") as info:
        main.PropagatingLLMClient(ScriptedLLM(error=failure)).chat_json("s", "u")
    assert info.value.__cause__ is failure
    for error in (MissingAPIKeyError("no key"), DeepSeekAccountError("balance", 402)):
        with pytest.raises(type(error)):
            main.PropagatingLLMClient(ScriptedLLM(error=error)).chat_json("s", "u")


# --------------------------------------------------------------------------- #
# /health
# --------------------------------------------------------------------------- #

def test_health_ok_never_touches_models(cfg):
    components = make_components(cfg)
    with client_for(components) as api:
        response = api.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok", "qdrant": "reachable", "collection": "cuad_clause", "points": 12,
        "models": {"embedding": "BAAI/bge-m3", "reranker": "BAAI/bge-reranker-v2-m3",
                   "llm": cfg["generation"]["model"]},
        "llm_api_key_configured": True, "detail": None,
    }
    assert components.retriever.calls == [] and components.generator.calls == []


@pytest.mark.parametrize(("qdrant", "reachable", "points", "detail"), [
    (FakeQdrant(exists=False), "reachable", None, "does not exist: run scripts/build_index.py"),
    (FakeQdrant(points=0), "reachable", 0, "is empty"),
    (FakeQdrant(error=ResponseHandlingException(ConnectionError("connection refused"))),
     "unreachable", None, "Qdrant is unreachable: ResponseHandlingException: connection refused"),
])
def test_health_degraded(cfg, qdrant, reachable, points, detail):
    components = make_components(cfg, qdrant=qdrant, retriever=FakeRetriever(reranker=None),
                                 cfg=deep_merge(cfg, {"generation": {"api_key": None}}))
    with client_for(components) as api:
        response = api.get("/health")
    body = response.json()
    assert response.status_code == 503
    assert body["status"] == "degraded" and body["qdrant"] == reachable
    assert body["points"] == points and detail in body["detail"]
    assert body["models"]["reranker"] is None and body["llm_api_key_configured"] is False


def test_health_answers_while_requests_queued_on_the_models_fill_the_threadpool(cfg):
    """Requests waiting on model_lock hold every shared worker; /health must not wait."""
    components = make_components(cfg)
    tokens = 2

    def default_limiter() -> anyio.CapacityLimiter:
        return anyio.to_thread.current_default_thread_limiter()

    with client_for(components) as api, ThreadPoolExecutor(tokens + 1) as pool:
        api.portal.call(lambda: setattr(default_limiter(), "total_tokens", tokens))
        components.model_lock.acquire()  # stands in for a long rerank or first weight load
        try:
            queued = [pool.submit(api.post, "/retrieve", json={"question": "q"})
                      for _ in range(tokens)]
            deadline = time.monotonic() + 10
            while api.portal.call(lambda: default_limiter().borrowed_tokens) < tokens:
                assert time.monotonic() < deadline, "requests never occupied the threadpool"
                time.sleep(0.01)
            health = pool.submit(api.get, "/health").result(timeout=5)
            assert all(not future.done() for future in queued)
        finally:
            components.model_lock.release()
        assert health.status_code == 200 and health.json()["status"] == "ok"
        assert [future.result(timeout=10).status_code for future in queued] == [200, 200]


# --------------------------------------------------------------------------- #
# /retrieve
# --------------------------------------------------------------------------- #

def test_retrieve_defaults_and_response_shape(cfg):
    components = make_components(cfg)
    with client_for(components) as api:
        response = api.post("/retrieve", json={"question": "Which law governs?"})
    assert response.status_code == 200
    body = response.json()
    assert components.retriever.calls == [{
        "question": "Which law governs?", "mode": cfg["retrieval"]["mode"],
        "use_reranker": cfg["retrieval"]["use_reranker"],
        "top_k": cfg["retrieval"]["rerank_top_k"], "document_id": None}]
    assert (body["question"], body["mode"], body["reranked"]) == ("Which law governs?",
                                                                   "hybrid", True)
    assert [chunk["rank"] for chunk in body["chunks"]] == [1, 2, 3, 4, 5]
    first = body["chunks"][0]
    expected = retrieved()[0].model_dump()
    assert first == {"rank": 1, **expected}
    assert set(body["latency_ms"]) == LATENCY_STAGES
    assert body["latency_ms"]["retrieval"] == 10.5 and body["latency_ms"]["total"] >= 0.0


def test_retrieve_explicit_mode_reranker_and_top_k(cfg):
    components = make_components(cfg)
    with client_for(components) as api:
        response = api.post("/retrieve", json={"question": "q", "top_k": 20, "mode": "dense",
                                               "use_reranker": False})
    assert response.status_code == 200
    assert components.retriever.calls[0] == {"question": "q", "mode": "dense",
                                             "use_reranker": False, "top_k": 20,
                                             "document_id": None}
    body = response.json()
    assert body["mode"] == "dense" and body["reranked"] is False and len(body["chunks"]) == 6


@pytest.mark.parametrize("payload", [
    {},
    {"question": ""},
    {"question": "   \n"},
    {"question": "x" * 2001},
    {"question": "q", "top_k": 0},
    {"question": "q", "top_k": 21},
    {"question": "q", "top_k": "five"},
    {"question": "q", "mode": "bm25"},
    {"question": "q", "use_reranker": "sometimes"},
])
def test_retrieve_validation_errors(cfg, payload):
    components = make_components(cfg)
    with client_for(components) as api:
        response = api.post("/retrieve", json=payload)
    assert response.status_code == 422
    assert components.retriever.calls == []


@pytest.mark.parametrize(("path", "extra"), [
    ("/retrieve", {"document_id": DOC}),
    ("/retrieve", {"document_filter": DOC}),
    ("/retrieve", {"scope": "contract"}),
    ("/ask", {"document_id": DOC}),
])
def test_no_document_filter_is_accepted(cfg, path, extra):
    components = make_components(cfg)
    with client_for(components) as api:
        response = api.post(path, json={"question": "Which law governs?", **extra})
    assert response.status_code == 422
    assert components.retriever.calls == [] and components.generator.calls == []


def test_openapi_request_schemas_expose_no_filter(cfg):
    schemas = main.create_app(components=make_components(cfg)).openapi()["components"]["schemas"]
    assert set(schemas["RetrieveRequest"]["properties"]) == {"question", "top_k", "mode",
                                                             "use_reranker"}
    assert set(schemas["AskRequest"]["properties"]) == {"question", "top_k"}


def test_top_k_defaults_and_bound_follow_the_served_config(cfg, tmp_path):
    """Tuned config: /retrieve defaults to rerank_top_k, /ask to context_chunks, and a top_k
    above fused_top_k is a 422 instead of silently returning fewer chunks."""
    tuned = deep_merge(cfg, {"retrieval": {"fused_top_k": 4, "rerank_top_k": 2},
                             "generation": {"context_chunks": 3}})
    llm, client = ScriptedLLM(), new_client(make_chunks())
    retriever = HybridRetriever(FakeEmbedder(), client, COLLECTION, reranker=FakeReranker(),
                                retrieval_cfg=tuned["retrieval"])
    generator = AnswerGenerator(main.PropagatingLLMClient(llm),  # capacity as build_components
                                max_context_chunks=tuned["retrieval"]["fused_top_k"])
    components = Components(cfg=tuned, retriever=retriever, generator=generator, qdrant=client,
                            collection=COLLECTION,
                            query_logger=QueryLogger(tmp_path / "query_log.jsonl"))
    question = "Which laws of the State govern this Agreement? Delaware"
    with client_for(components) as api:
        default_retrieve = api.post("/retrieve", json={"question": question})
        full_pool = api.post("/retrieve", json={"question": question, "top_k": 4,
                                                "use_reranker": False})
        too_many = [api.post(path, json={"question": question, "top_k": 5})
                    for path in ("/retrieve", "/ask")]
        default_ask = api.post("/ask", json={"question": question})
        explicit_ask = api.post("/ask", json={"question": question, "top_k": 4})

    assert default_retrieve.status_code == 200 and len(default_retrieve.json()["chunks"]) == 2
    assert full_pool.status_code == 200 and len(full_pool.json()["chunks"]) == 4
    for response in too_many:
        assert response.status_code == 422
        (error,) = response.json()["detail"]
        assert error["loc"] == ["body", "top_k"] and error["ctx"] == {"le": 4}
        assert "retrieval.fused_top_k" in error["msg"]
    assert default_ask.status_code == 200 and explicit_ask.status_code == 200
    offered = [len(re.findall(r"^chunk_id: ", user, flags=re.MULTILINE)) for user in llm.users]
    assert offered == [3, 4]  # generation.context_chunks by default, then the request's top_k
    assert [record["top_k"] for record in read_jsonl(tmp_path / "query_log.jsonl")] == [2, 4, 3, 4]


def test_retrieve_reranker_not_configured_is_400(cfg):
    components = make_components(cfg, retriever=FakeRetriever(reranker=None))
    with client_for(components) as api:
        rejected = api.post("/retrieve", json={"question": "q"})
        accepted = api.post("/retrieve", json={"question": "q", "use_reranker": False})
    assert rejected.status_code == 400 and "no reranker" in rejected.json()["detail"]
    assert accepted.status_code == 200
    assert len(components.retriever.calls) == 1


@pytest.mark.parametrize("error", [
    ResponseHandlingException(ConnectionError("connection refused")),
    UnexpectedResponse(404, "Not Found", b"collection not found", httpx.Headers()),
])
def test_retrieve_vector_store_errors_are_503(cfg, error):
    components = make_components(cfg, retriever=FakeRetriever(error=error))
    with client_for(components) as api:
        response = api.post("/retrieve", json={"question": "q"})
    assert response.status_code == 503
    assert response.json()["detail"].startswith("vector store unavailable")


def test_other_retrieval_errors_are_not_masked(cfg):
    components = make_components(cfg, retriever=FakeRetriever(error=RuntimeError("bug")))
    with client_for(components, raise_server_exceptions=False) as api:
        assert api.post("/retrieve", json={"question": "q"}).status_code == 500


# --------------------------------------------------------------------------- #
# /ask
# --------------------------------------------------------------------------- #

def test_ask_happy_path(cfg):
    chunks = retrieved()
    generator = FakeGenerator(cite=[chunks[2].chunk_id, chunks[0].chunk_id])
    components = make_components(cfg, generator=generator)
    with client_for(components) as api:
        response = api.post("/ask", json={"question": "Which law governs?", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert components.retriever.calls == [{
        "question": "Which law governs?", "mode": cfg["retrieval"]["mode"],
        "use_reranker": cfg["retrieval"]["use_reranker"], "top_k": 3, "document_id": None}]
    assert generator.calls == [("Which law governs?", [c.chunk_id for c in chunks[:3]])]
    assert body["answer"] == "Delaware law governs." and body["supported"] is True
    fields = ("chunk_id", "document_id", "display_name", "section_title", "text")
    assert body["sources"] == [chunks[2].model_dump(include=set(fields)),
                               chunks[0].model_dump(include=set(fields))]
    assert list(body["sources"][0]) == list(fields)
    assert body["document_ids"] == [DOC] and body["invalid_source_ids"] == []
    assert set(body["latency_ms"]) == LATENCY_STAGES | {"generation"}


def test_ask_unsupported_answer_has_no_sources(cfg):
    components = make_components(cfg, generator=FakeGenerator(supported=False))
    with client_for(components) as api:
        response = api.post("/ask", json={"question": "Is there a non-compete?"})
    assert response.status_code == 200
    body = response.json()
    assert body["supported"] is False and body["answer"] == INSUFFICIENT_EVIDENCE_MESSAGE
    assert body["sources"] == [] and body["document_ids"] == []


def test_ask_surfaces_invalid_source_ids(cfg):
    """Real AnswerGenerator validation: an invented id is reported, never shown as a source."""
    llm = ScriptedLLM(extra_ids=("made_up_chunk_9999",))
    generator = AnswerGenerator(main.PropagatingLLMClient(llm), max_context_chunks=10)
    components = make_components(cfg, generator=generator)
    with client_for(components) as api:
        response = api.post("/ask", json={"question": "Which law governs?", "top_k": 4})
    body = response.json()
    assert response.status_code == 200 and body["supported"] is True
    assert [source["chunk_id"] for source in body["sources"]] == [retrieved()[0].chunk_id]
    assert body["invalid_source_ids"] == ["made_up_chunk_9999"]
    assert len(re.findall(r"^chunk_id: ", llm.users[0], flags=re.MULTILINE)) == 4


@pytest.mark.parametrize("payload", [
    {"question": ""}, {"question": "  "}, {"question": "q", "top_k": 0},
    {"question": "q", "top_k": 21}, {"top_k": 5},
])
def test_ask_validation_errors(cfg, payload):
    components = make_components(cfg)
    with client_for(components) as api:
        assert api.post("/ask", json=payload).status_code == 422
    assert components.retriever.calls == []


@pytest.mark.parametrize("api_key", [None, "", "   "])
def test_ask_missing_key_is_503_before_any_work(cfg, api_key):
    components = make_components(cfg, cfg=deep_merge(cfg, {"generation": {"api_key": api_key}}))
    with client_for(components) as api:
        response = api.post("/ask", json={"question": "Which law governs?"})
        still_retrieves = api.post("/retrieve", json={"question": "Which law governs?"})
    assert response.status_code == 503
    assert response.json()["detail"] == MISSING_KEY_MESSAGE
    assert "DEEPSEEK_API_KEY" in MISSING_KEY_MESSAGE and ".env" in MISSING_KEY_MESSAGE
    assert still_retrieves.status_code == 200
    assert len(components.retriever.calls) == 1 and components.generator.calls == []


@pytest.mark.parametrize(("error", "message"), [
    (MissingAPIKeyError("DEEPSEEK_API_KEY is not set (environment or .env)"),
     "DEEPSEEK_API_KEY is not set"),
    (DeepSeekAccountError("insufficient DeepSeek balance (HTTP 402): top up the account", 402),
     "insufficient DeepSeek balance"),
])
def test_ask_key_and_account_errors_are_503(cfg, error, message):
    for generator in (FakeGenerator(error=error),
                      AnswerGenerator(main.PropagatingLLMClient(ScriptedLLM(error=error)))):
        with client_for(make_components(cfg, generator=generator)) as api:
            response = api.post("/ask", json={"question": "Which law governs?"})
        assert response.status_code == 503
        assert message in response.json()["detail"]


def test_ask_llm_errors_are_502(cfg):
    error = LLMError("DeepSeek gave no valid JSON object after 3 attempt(s)")
    generators = (FakeGenerator(error=error),
                  AnswerGenerator(main.PropagatingLLMClient(ScriptedLLM(error=error))))
    for generator in generators:
        with client_for(make_components(cfg, generator=generator)) as api:
            response = api.post("/ask", json={"question": "Which law governs?"})
        assert response.status_code == 502
        assert "no valid JSON object" in response.json()["detail"]


# --------------------------------------------------------------------------- #
# query logging
# --------------------------------------------------------------------------- #

def test_query_log_records_every_stage_without_chunk_text(cfg, tmp_path):
    log_path = tmp_path / "logs" / "query_log.jsonl"
    chunks = retrieved()
    components = make_components(cfg, query_logger=QueryLogger(log_path),
                                 generator=FakeGenerator(cite=[chunks[1].chunk_id]))
    with client_for(components) as api:
        api.post("/retrieve", json={"question": "Which law governs?", "top_k": 2})
        api.post("/ask", json={"question": "Who are the parties?", "top_k": 3})
    retrieve_record, ask_record = read_jsonl(log_path)

    assert retrieve_record["endpoint"] == "/retrieve" and retrieve_record["top_k"] == 2
    assert retrieve_record["question"] == "Which law governs?"
    assert retrieve_record["collection"] == "cuad_clause" and retrieve_record["timestamp"]
    assert retrieve_record["scope"] == "global" and retrieve_record["document_filter"] is None
    assert "answer" not in retrieve_record
    assert set(retrieve_record["latency_ms"]) == LATENCY_STAGES
    for name in TRACE_LISTS:
        assert all("text" not in chunk for chunk in retrieve_record[name])
    assert [c["chunk_id"] for c in retrieve_record["dense_results"]] == [c.chunk_id
                                                                        for c in chunks]
    assert retrieve_record["rrf_results"][0]["rrf_score"] == chunks[0].rrf_score
    assert len(retrieve_record["reranked_results"]) == 2

    assert ask_record["endpoint"] == "/ask" and ask_record["question"] == "Who are the parties?"
    assert ask_record["answer"] == "Delaware law governs." and ask_record["supported"] is True
    assert ask_record["source_chunk_ids"] == [chunks[1].chunk_id]
    assert ask_record["invalid_source_ids"] == [] and ask_record["model"] == "fake-llm"
    assert set(ask_record["latency_ms"]) == LATENCY_STAGES | {"generation"}
    assert "error" not in ask_record


def test_query_log_records_llm_failures_and_never_fails_a_request(cfg, tmp_path):
    log_path = tmp_path / "query_log.jsonl"
    components = make_components(cfg, query_logger=QueryLogger(log_path),
                                 generator=FakeGenerator(error=LLMError("HTTP 500")))
    with client_for(components) as api:
        assert api.post("/ask", json={"question": "q"}).status_code == 502
    (record,) = read_jsonl(log_path)
    assert record["error"] == "HTTP 500" and "answer" not in record

    components = make_components(cfg, query_logger=BrokenLogger())
    with client_for(components) as api:
        assert api.post("/retrieve", json={"question": "q"}).status_code == 200
        assert api.post("/ask", json={"question": "q"}).status_code == 200


# --------------------------------------------------------------------------- #
# end to end with the real retriever and generator (in-memory Qdrant, fake models)
# --------------------------------------------------------------------------- #

def test_end_to_end_in_memory(cfg, tmp_path):
    embedder = FakeEmbedder()
    client = new_client(make_chunks())
    retriever = HybridRetriever(embedder, client, COLLECTION, reranker=FakeReranker(),
                                retrieval_cfg=cfg["retrieval"])
    generator = AnswerGenerator(main.PropagatingLLMClient(ScriptedLLM()), max_context_chunks=10)
    components = Components(cfg=cfg, retriever=retriever, generator=generator, qdrant=client,
                            collection=COLLECTION,
                            query_logger=QueryLogger(tmp_path / "query_log.jsonl"))
    with client_for(components) as api:
        health = api.get("/health").json()
        assert embedder.query_calls == []
        found = api.post("/retrieve", json={
            "question": "Which laws of the State govern this Agreement? Delaware", "top_k": 3})
        answered = api.post("/ask", json={
            "question": "Which state's laws govern the agreement? Delaware", "top_k": 2})
    assert health["status"] == "ok" and health["points"] == len(make_chunks())
    assert found.status_code == 200
    top = found.json()["chunks"][0]
    assert top["section_title"] == "Governing Law" and "Delaware" in top["text"]
    assert top["rerank_rank"] == 1 and top["rrf_rank"] is not None
    assert answered.status_code == 200
    body = answered.json()
    assert body["supported"] is True and body["invalid_source_ids"] == []
    assert body["sources"][0]["section_title"] == "Governing Law"
    assert body["document_ids"] == [body["sources"][0]["document_id"]]
    assert embedder.query_calls == [
        ["Which laws of the State govern this Agreement? Delaware"],
        ["Which state's laws govern the agreement? Delaware"]]
    assert len(read_jsonl(tmp_path / "query_log.jsonl")) == 2


# --------------------------------------------------------------------------- #
# scripts/run_server.py
# --------------------------------------------------------------------------- #

def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_script_{name}",
                                                  PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_server_starts_uvicorn_in_factory_mode(monkeypatch):
    run_server = _load_script("run_server")
    calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(run_server.uvicorn, "run", lambda app, **kw: calls.append((app, kw)))

    assert run_server.main([]) == 0
    assert run_server.main(["--host", "0.0.0.0", "--port", "9000", "--reload"]) == 0
    (app, default), (_, custom) = calls
    assert app == "src.api.main:create_app"
    module, attr = app.split(":")
    assert callable(getattr(importlib.import_module(module), attr))
    assert default == {"factory": True, "host": "127.0.0.1", "port": 8000, "reload": False,
                       "reload_dirs": None, "app_dir": str(PROJECT_ROOT)}
    assert custom == {**default, "host": "0.0.0.0", "port": 9000, "reload": True,
                      "reload_dirs": [str(PROJECT_ROOT / "src")]}
    for bad in ("0", "65536", "http"):
        with pytest.raises(SystemExit):
            run_server.parse_args(["--port", bad])


def test_run_server_warns_when_binding_beyond_loopback(monkeypatch, capsys):
    run_server = _load_script("run_server")
    monkeypatch.setattr(run_server.uvicorn, "run", lambda app, **kw: None)
    for host in ("127.0.0.1", "localhost", "::1"):
        run_server.main(["--host", host])
        assert capsys.readouterr().err == ""
    for host in ("0.0.0.0", "::", "192.168.1.20", "api.example.org"):
        run_server.main(["--host", host])
        err = capsys.readouterr().err
        assert f"binding {host}" in err and "no authentication" in err
        assert "reverse proxy" in err

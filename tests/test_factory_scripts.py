"""src/factory.py builders and loaders, scripts/prepare_data.py and scripts/build_index.py.

Offline and fast: synthetic CUAD-format data in tmp_path, a whitespace token counter instead
of the HF tokenizer, qdrant ":memory:", a fake embedder and fake LLM clients. No model
weights are loaded and no network calls are made.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from qdrant_client import QdrantClient

from src import factory
from src.chunking.chunk_utils import WhitespaceTokenCounter
from src.chunking.clause_chunker import ClauseChunker
from src.config import PROJECT_ROOT, deep_merge, load_config
from src.data.normalizer import TextNormalizer
from src.data.schemas import (
    ALLOWED_PAYLOAD_KEYS,
    BenchmarkQuery,
    Chunk,
    ChunkRelevance,
    ContractDocument,
    RetrievedChunk,
)
from src.embeddings.bge_m3 import BGEM3Embedder
from src.evaluation.evaluator import _base_client
from src.evaluation.llm_judge import LLMJudge
from src.generation.answer_generator import AnswerGenerator
from src.generation.deepseek_client import DeepSeekClient
from src.generation.llm_cache import CachedLLMClient
from src.generation.llm_client import LLMClient
from src.generation.prompts import CORRECTNESS_JUDGE_PROMPT, FAITHFULNESS_JUDGE_PROMPT
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.utils.hashing import file_sha256
from src.utils.io import read_json, read_jsonl, write_json, write_jsonl
from src.utils.logging import QueryLogger
from src.vectorstore.collection import create_collection
from src.vectorstore.indexer import index_chunks
from tests.test_retrieval import DIM, FakeEmbedder

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_script_{name}",
                                                  PROJECT_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_data = _load_script("prepare_data")
build_index = _load_script("build_index")

# --------------------------------------------------------------------------- #
# synthetic CUAD
# --------------------------------------------------------------------------- #

TRAIN_TITLES = ["ALPHACO_01_01_2001-EX-10-SUPPLY AGREEMENT",
                "BETACO_02_02_2002-EX-10-LICENSE AGREEMENT",
                "GAMMACO_03_03_2003-EX-10-SERVICES AGREEMENT"]
TEST_TITLES = ["DELTACO_04_04_2004-EX-10-DISTRIBUTOR AGREEMENT"]
TITLES = TRAIN_TITLES + TEST_TITLES
MAX_TOKENS = 40
PROCESSED_FILES = ("contracts/contracts.jsonl", "evaluation/annotations.jsonl",
                   "evaluation/queries.jsonl", "evaluation/splits.json",
                   "chunks/chunks_clause.jsonl", "evaluation/relevance_clause.jsonl",
                   "manifest_clause.json", "stats.json")


def _question(category: str) -> str:
    return (f'Highlight the parts (if any) of this contract related to "{category}" that '
            "should be reviewed by a lawyer.")


def _context(title: str) -> str:
    name = title.split("_")[0]
    filler = " ".join(f"{name.lower()}{i}" for i in range(22))
    return (f"{name} AGREEMENT\r\n\r\n\r\n\r\n"
            f"1. Definitions\nCapitalized  terms have the meanings below. {filler}.\n\n"
            f"2. Term\nThe term of this Agreement is five (5) years from the Effective Date. "
            f"{filler}.\n\n"
            f"3. Governing Law\nThis Agreement shall be governed by the laws of  the State of "
            f"Delaware. {filler}.\n\n"
            f"4. Confidentiality\nEach party shall keep the other party’s information "
            f"confidential. {filler}.\n")


def _entry(title: str) -> dict:
    ctx = _context(title)
    spans = {
        "Governing Law": ["governed by the laws of  the State of Delaware"],
        "Expiration Date": ["five (5) years from the Effective Date"],
        # long span crossing clauses, so it can be split across chunks
        "Renewal Term": [ctx[ctx.index("The term of"):ctx.index("Delaware") + len("Delaware")]],
        "Audit Rights": [],
    }
    qas = [{"id": f"{title}__{category}", "question": _question(category),
            "is_impossible": not answers,
            "answers": [{"text": text, "answer_start": ctx.index(text)} for text in answers]}
           for category, answers in spans.items()]
    return {"title": title, "paragraphs": [{"context": ctx, "qas": qas}]}


@pytest.fixture
def cfg(tmp_path: Path) -> dict:
    split_dir = tmp_path / "annotations"
    write_json(split_dir / "train_separate_questions.json",
               {"data": [{"title": t, "paragraphs": []} for t in TRAIN_TITLES]})
    write_json(split_dir / "test.json",
               {"data": [{"title": t, "paragraphs": []} for t in TEST_TITLES]})
    cuad_json = write_json(tmp_path / "CUAD_v1.json",
                           {"version": "synthetic", "data": [_entry(t) for t in TITLES]})
    return deep_merge(load_config(), {
        "paths": {"cuad_json": str(cuad_json), "split_dir": str(split_dir),
                  "processed_dir": str(tmp_path / "processed"),
                  "outputs_dir": str(tmp_path / "outputs")},
        # 3 official train titles -> round(3 * 0.34) = 1 dev contract
        "dataset": {"dev_fraction_of_train": 0.34, "contract_limit": None},
        "chunking": {"target_tokens": 30, "max_tokens": MAX_TOKENS,
                     "overlap_tokens": 5, "min_tokens": 5},
        "embedding": {"device": "cpu"},
        "qdrant": {"url": ":memory:", "api_key": None},
        "reranker": {"device": "cpu", "cache_dir": str(tmp_path / "rerank_cache")},
        "generation": {"api_key": None, "cache_dir": str(tmp_path / "llm_cache")},
        "logging": {"log_queries": True, "query_log_path": str(tmp_path / "queries.jsonl")},
    })


@pytest.fixture
def whitespace_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(factory, "build_token_counter", lambda cfg: WhitespaceTokenCounter())


@pytest.fixture
def prepared(cfg: dict, whitespace_counter: None) -> dict:
    assert prepare_data.main([], cfg=cfg) == 0
    return cfg


def _processed(cfg: dict) -> Path:
    return Path(cfg["paths"]["processed_dir"])


# --------------------------------------------------------------------------- #
# factory: import, paths, data-preparation builders
# --------------------------------------------------------------------------- #

def test_importing_factory_loads_no_heavy_libraries():
    code = ("import sys, src.factory; print(sorted(m for m in ('torch', 'transformers', "
            "'qdrant_client', 'openai') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True,
                         text=True, check=True, timeout=60)
    assert out.stdout.strip() == "[]"


def test_processed_paths_layout(cfg):
    paths = factory.processed_paths(cfg)
    root = _processed(cfg)
    assert paths.contracts == root / "contracts" / "contracts.jsonl"
    assert paths.annotations == root / "evaluation" / "annotations.jsonl"
    assert paths.queries == root / "evaluation" / "queries.jsonl"
    assert paths.splits == root / "evaluation" / "splits.json"
    assert paths.stats == root / "stats.json"
    assert paths.embeddings_dir == root / "embeddings"
    assert paths.chunks("clause") == root / "chunks" / "chunks_clause.jsonl"
    assert paths.relevance("clause") == root / "evaluation" / "relevance_clause.jsonl"
    with pytest.raises(ValueError, match="unknown chunking strategy"):
        paths.chunks("semantic")
    relative = deep_merge(cfg, {"paths": {"processed_dir": "data/processed"}})
    assert factory.processed_paths(relative).root == PROJECT_ROOT / "data" / "processed"


def test_build_normalizer_uses_config(cfg):
    assert isinstance(factory.build_normalizer(cfg), TextNormalizer)
    assert factory.build_normalizer(cfg).normalize("“A”").text == '"A"'
    keep = deep_merge(cfg, {"normalization": {"normalize_quotes": False}})
    assert factory.build_normalizer(keep).normalize("“A”").text == "“A”"


def test_build_token_counter_and_chunkers(cfg, monkeypatch):
    counter = factory.build_token_counter(cfg)
    assert counter.model_name == cfg["chunking"]["tokenizer"]

    clause = factory.build_chunker(cfg, "clause", counter=WhitespaceTokenCounter())
    assert isinstance(clause, ClauseChunker)
    assert (clause.target_tokens, clause.max_tokens, clause.overlap_tokens,
            clause.min_tokens) == (30, MAX_TOKENS, 5, 5)

    sentinel = WhitespaceTokenCounter()
    monkeypatch.setattr(factory, "build_token_counter", lambda cfg: sentinel)
    default = factory.build_chunker(cfg)      # clause chunker + configured counter
    assert isinstance(default, ClauseChunker) and default.counter is sentinel
    with pytest.raises(ValueError, match="unknown chunking strategy"):
        factory.build_chunker(cfg, "semantic")


# --------------------------------------------------------------------------- #
# factory: embedding, vector store, retrieval
# --------------------------------------------------------------------------- #

def test_build_embedder_maps_config_without_loading_weights(cfg):
    emb = deep_merge(cfg, {"embedding": {"device": "cuda", "batch_size": 3,
                                         "max_length_passage": 512, "max_length_query": 64}})
    embedder = factory.build_embedder(emb)
    assert isinstance(embedder, BGEM3Embedder)
    assert embedder.model_name == cfg["embedding"]["model"]
    assert (embedder.device, embedder.batch_size) == ("cuda", 3)
    assert (embedder.max_length_passage, embedder.max_length_query) == (512, 64)
    assert embedder.dtype == torch.float16
    assert embedder._model is None                      # weights load lazily
    no_fp16 = factory.build_embedder(deep_merge(emb, {"embedding": {"use_fp16": False}}))
    assert no_fp16.dtype == torch.float32
    assert factory.build_embedder(cfg).fingerprint["dtype"] == "float32"   # cpu


def test_build_embedding_cache_location_and_fingerprint(cfg):
    cache = factory.build_embedding_cache(cfg, fingerprint={"dtype": "float32"})
    assert cache.directory == _processed(cfg) / "embeddings" / "BAAI_bge-m3" / "clause"
    assert cache.model_name == cfg["embedding"]["model"]
    assert cache.fingerprint == {"dtype": "float32"}


def test_build_qdrant_memory_client(cfg):
    assert isinstance(factory.build_qdrant(cfg), QdrantClient)


def test_build_reranker_maps_config(cfg, tmp_path):
    reranker = factory.build_reranker(cfg)
    rr = cfg["reranker"]
    assert isinstance(reranker, CrossEncoderReranker)
    assert (reranker.model_name, reranker.max_length, reranker.batch_size) == (
        rr["model"], rr["max_length"], rr["batch_size"])
    assert reranker.query_max_tokens == int(rr["max_length"] * rr["query_max_fraction"])
    assert reranker.contextual_header is cfg["indexing"]["contextual_header"]
    assert reranker.cache.path == tmp_path / "rerank_cache" / "rerank_scores.jsonl"
    assert reranker._model is None
    assert factory.build_reranker(cfg, cached=False).cache is None
    no_header = deep_merge(cfg, {"indexing": {"contextual_header": False}})
    assert factory.build_reranker(no_header).contextual_header is False


def test_build_query_logger(cfg, tmp_path):
    logger = factory.build_query_logger(cfg)
    assert isinstance(logger, QueryLogger) and logger.path == tmp_path / "queries.jsonl"
    assert factory.build_query_logger(deep_merge(cfg, {"logging": {"log_queries": False}})) \
        is None


def test_build_retriever_wires_components(cfg, monkeypatch):
    client = QdrantClient(":memory:")
    embedder = FakeEmbedder()
    create_collection(client, "cuad_clause", dense_dim=DIM)
    chunk = Chunk(chunk_id="doc_chunk_0000", document_id="doc", display_name="Doc",
                  chunk_index=0, text="This Agreement is governed by Delaware law.",
                  start_char=0, end_char=43, token_count=7)
    index_chunks(client, "cuad_clause", [chunk], embedder, None, contextual_header=True,
                 show_progress=False)

    retriever = factory.build_retriever(cfg, with_reranker=False, embedder=embedder,
                                        client=client)
    assert isinstance(retriever, HybridRetriever)
    assert retriever.collection == "cuad_clause" and retriever.reranker is None
    assert retriever.cfg == {**cfg["retrieval"]}
    result = retriever.retrieve("governed by Delaware law", use_reranker=False, top_k=1)
    assert [c.chunk_id for c in result.chunks] == ["doc_chunk_0000"]

    monkeypatch.setattr(factory, "build_embedder", lambda cfg: FakeEmbedder())
    built = factory.build_retriever(cfg)                          # builds everything
    assert built.collection == "cuad_clause"
    assert isinstance(built.reranker, CrossEncoderReranker)
    assert isinstance(built.embedder, FakeEmbedder)
    custom = factory.build_retriever(cfg, collection="other", with_reranker=False,
                                     query_logger=factory.build_query_logger(cfg))
    assert custom.collection == "other" and isinstance(custom.query_logger, QueryLogger)


# --------------------------------------------------------------------------- #
# factory: generation and judging
# --------------------------------------------------------------------------- #

class FakeLLM(LLMClient):
    """Returns ``responses`` in call order (the last one repeats) and counts calls."""

    model = "fake-llm"

    def __init__(self, *responses: dict) -> None:
        self.responses = responses
        self.calls = 0
        self.usage_totals = {"calls": 0}

    def chat_json(self, system: str, user: str, temperature: float = 0.0,
                  max_tokens: int = 800) -> tuple[dict, str]:
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        self.usage_totals["calls"] += 1
        return dict(response), json.dumps(response)


def _retrieved() -> RetrievedChunk:
    return RetrievedChunk(chunk_id="doc_chunk_0000", document_id="doc", display_name="Doc",
                          text="Governed by Delaware law.", start_char=0, end_char=25)


def test_build_llm_deepseek_and_cache(cfg, tmp_path):
    gen = cfg["generation"]
    raw = factory.build_llm(cfg, cached=False)
    assert isinstance(raw, DeepSeekClient)
    assert (raw.model, raw.base_url, raw.timeout, raw.max_retries) == (
        gen["model"], gen["base_url"], gen["timeout_seconds"], gen["max_retries"])
    assert (raw.disable_thinking, raw.empty_response_retries) == (
        gen["disable_thinking"], gen["empty_response_retries"])

    cached = factory.build_llm(cfg)
    assert isinstance(cached, CachedLLMClient) and isinstance(cached.inner, DeepSeekClient)
    assert cached.cache_dir == tmp_path / "llm_cache" and not cached.refresh
    shared = factory.build_llm(cfg, inner=raw, validate=factory.answer_payload_ok, refresh=True)
    assert shared.inner is raw and shared.validate is factory.answer_payload_ok
    assert shared.refresh
    relative = deep_merge(cfg, {"generation": {"cache_dir": "data/outputs/llm_cache"}})
    assert factory.build_llm(relative).cache_dir == PROJECT_ROOT / "data/outputs/llm_cache"


def test_payload_validators():
    assert factory.answer_payload_ok({"answer": "x", "supported": False})
    assert factory.answer_payload_ok({"answer": "x", "supported": "yes"})
    # everything AnswerGenerator reports as a schema problem is rejected
    for bad in ({"answer": 3, "supported": True}, {"answer": "x"},
                {"answer": "x", "supported": None}, {"answer": "x", "supported": "maybe"},
                {"answer": "x", "supported": 7}, ["not", "an", "object"]):
        assert not factory.answer_payload_ok(bad), bad
    assert factory.correctness_payload_ok({"correctness": 4})
    assert factory.correctness_payload_ok({"correctness": "3"})
    for bad in ({"faithfulness": 4}, {"correctness": "great"}, {"correctness": True}, {}):
        assert not factory.correctness_payload_ok(bad), bad
    assert factory.faithfulness_payload_ok({"faithfulness": 2, "unsupported_claims": []})
    for bad in ({"correctness": 4}, {"faithfulness": None}, {}):
        assert not factory.faithfulness_payload_ok(bad), bad


def test_build_generator_caches_valid_answers_only(cfg):
    gen = cfg["generation"]
    good = FakeLLM({"answer": "Delaware law.", "supported": True,
                    "source_chunk_ids": ["doc_chunk_0000"]})
    generator = factory.build_generator(cfg, inner=good)
    assert isinstance(generator, AnswerGenerator)
    assert (generator.max_context_chunks, generator.temperature, generator.max_tokens) == (
        gen["context_chunks"], gen["temperature"], gen["max_tokens"])
    assert generator.llm.validate is factory.answer_payload_ok
    first = generator.generate("Which law governs?", [_retrieved()])
    second = generator.generate("Which law governs?", [_retrieved()])
    assert first.supported and second.source_chunk_ids == ["doc_chunk_0000"]
    assert good.calls == 1                                  # second answer from the cache

    bad = FakeLLM({"text": "no schema"})
    broken = factory.build_generator(cfg, inner=bad)
    for _ in range(2):
        assert broken.generate("Which state?", [_retrieved()]).parse_error
    assert bad.calls == 2                                   # invalid responses are not cached

    # 'supported' that parse_bool cannot read is a failed answer: not cached, retried next time
    cited = {"answer": "Delaware law.", "source_chunk_ids": ["doc_chunk_0000"]}
    flaky = FakeLLM({**cited, "supported": "maybe"}, {**cited, "supported": True})
    retried = factory.build_generator(cfg, inner=flaky)
    assert "'supported' must be a boolean" in retried.generate("Which law applies?",
                                                              [_retrieved()]).parse_error
    for _ in range(2):
        assert retried.generate("Which law applies?", [_retrieved()]).supported
    assert flaky.calls == 2                                 # the valid retry is cached

    assert factory.build_generator(cfg, llm=good).llm is good


def test_build_judge_caches_only_the_score_each_prompt_asks_for(cfg, tmp_path):
    inner = FakeLLM({"faithfulness": 4, "reason": "wrong key"},     # correctness call: unusable
                    {"correctness": 4, "reason": "ok"},            # correctness retry
                    {"correctness": 3},                             # faithfulness call: unusable
                    {"faithfulness": 4, "unsupported_claims": []})  # faithfulness retry
    judge = factory.build_judge(cfg, inner=inner)
    assert isinstance(judge, LLMJudge)
    assert judge.max_tokens == cfg["generation"]["judge_max_tokens"]
    router = judge.llm
    assert isinstance(router, factory.PromptRoutedLLMClient) and router.inner is inner
    assert {prompt: route.validate for prompt, route in router.routes.items()} == {
        CORRECTNESS_JUDGE_PROMPT: factory.correctness_payload_ok,
        FAITHFULNESS_JUDGE_PROMPT: factory.faithfulness_payload_ok}
    for route in router.routes.values():
        assert isinstance(route, CachedLLMClient) and route.inner is inner
        assert route.cache_dir == tmp_path / "llm_cache"

    scores = [judge.correctness("q?", ["gold"], "answer") for _ in range(3)]
    assert [s["correctness"] for s in scores] == [None, 4, 4]   # the failure was not cached
    assert scores[2]["label"] == "correct" and inner.calls == 2
    chunks = [_retrieved()]
    assert [judge.faithfulness("q?", "answer", chunks)["faithfulness"]
            for _ in range(3)] == [None, 4, 4]
    assert inner.calls == 4
    assert router.stats == {"hits": 2, "misses": 4}
    assert router.model == "fake-llm" and router.usage_totals == {"calls": 4}
    with pytest.raises(ValueError, match="no LLM client"):
        router.chat_json("an unregistered system prompt", "user")

    generator = factory.build_generator(cfg, inner=inner)
    assert _base_client(generator.llm) is _base_client(router) is inner  # usage counted once
    assert factory.build_judge(cfg, llm=inner).llm is inner
    default = factory.build_judge(cfg).llm                  # one new DeepSeekClient for both
    assert isinstance(default.inner, DeepSeekClient)
    assert all(route.inner is default.inner for route in default.routes.values())


# --------------------------------------------------------------------------- #
# scripts/prepare_data.py
# --------------------------------------------------------------------------- #

def test_prepare_data_writes_all_outputs(prepared):
    cfg, root = prepared, _processed(prepared)
    for name in PROCESSED_FILES:
        assert (root / name).is_file(), name

    contracts = read_jsonl(root / "contracts/contracts.jsonl")
    assert [c["title"] for c in contracts] == TITLES
    for row in contracts:      # retrieval side: exactly the annotation-free schema
        assert set(row) == set(ContractDocument.model_fields)
        assert not set(row) & {"qas", "answers", "annotations", "question", "category"}
        assert "\r" not in row["normalized_text"]
    docs = {c["document_id"]: ContractDocument(**c) for c in contracts}

    annotations = factory.load_annotation_records(cfg)
    assert len(annotations) == 3 * len(TITLES)
    for ann in annotations:
        doc = docs[ann.document_id]
        assert ann.alignment_ok
        assert doc.normalized_text[ann.normalized_start:ann.normalized_end] == \
            ann.normalized_answer_text
    assert any("  " in a.answer_text and "  " not in a.normalized_answer_text
               for a in annotations)

    queries = factory.load_queries(cfg)
    assert len(queries) == 4 * len(TITLES)
    assert sum(q.is_answerable for q in queries) == 3 * len(TITLES)
    assert {q.split for q in factory.load_queries(cfg, split="test")} == {"test"}
    assert {q.document_id for q in factory.load_queries(cfg, split="test")} == {
        d.document_id for d in docs.values() if d.title in TEST_TITLES}

    splits = read_json(root / "evaluation/splits.json")
    assert splits["split_source"] == "official"
    assert splits["counts"] == {"train": 2, "dev": 1, "test": 1}
    assert {c["title"]: c["split"] for c in splits["contracts"]}[TEST_TITLES[0]] == "test"

    for strategy in ("clause",):
        chunks = factory.load_chunks(cfg, strategy)
        assert chunks and {c.chunking_strategy for c in chunks} == {strategy}
        for chunk in chunks:
            assert chunk.text == docs[chunk.document_id].normalized_text[
                chunk.start_char:chunk.end_char]
            assert chunk.token_count <= MAX_TOKENS
        assert set(read_jsonl(root / f"chunks/chunks_{strategy}.jsonl")[0]) == set(
            Chunk.model_fields)
        relevance = factory.load_relevance(cfg, strategy)
        assert list(relevance) == [q.query_id for q in queries]
        chunk_ids = {c.chunk_id for c in chunks}
        for query in queries:
            row = relevance[query.query_id]
            assert set(row.relevant_chunk_ids) <= chunk_ids
            assert bool(row.relevant_chunk_ids) == query.is_answerable


def test_prepare_data_stats(prepared):
    stats = read_json(_processed(prepared) / "stats.json")
    assert {"source", "limit", "split_source", "contracts", "queries", "alignment",
            "strategies", "chunking", "config"} <= set(stats)
    assert stats["split_source"] == "official" and stats["limit"] is None
    assert stats["contracts"] == {"total": 4, "by_split": {"train": 2, "dev": 1, "test": 1}}
    assert stats["queries"]["by_split"]["test"] == {"total": 4, "answerable": 3,
                                                    "unanswerable": 1}
    assert (stats["queries"]["answerable"], stats["queries"]["unanswerable"]) == (12, 4)
    assert stats["alignment"] == {"spans": 12, "exact": 12, "realigned": 0, "unaligned": 0,
                                  "empty_normalized_span": 0, "usable": 12}
    assert stats["strategies"] == ["clause"]
    for strategy in ("clause",):
        block = stats["chunking"][strategy]
        assert block["chunks"] == len(factory.load_chunks(prepared, strategy))
        assert set(block["token_count"]) == {"min", "median", "p95", "max", "mean"}
        assert block["token_count"]["max"] <= MAX_TOKENS
        rel = block["relevance"]
        assert rel["answerable_queries"] == 12 and rel["with_relevant_chunk"] == 12
        assert rel["relevant_coverage"] == 1.0
        assert 0.0 <= rel["spans_split_across_chunks_rate"] <= 1.0


def test_prepare_data_is_deterministic(prepared):
    root = _processed(prepared)
    first = {name: (root / name).read_bytes() for name in PROCESSED_FILES}
    assert prepare_data.main([], cfg=prepared) == 0
    assert {name: (root / name).read_bytes() for name in PROCESSED_FILES} == first


def test_prepare_data_limit_warns_about_empty_splits(cfg, whitespace_counter, caplog):
    with caplog.at_level(logging.WARNING):
        assert prepare_data.main(["--limit", "1"], cfg=cfg) == 0
    stats = read_json(_processed(cfg) / "stats.json")
    assert stats["limit"] == 1 and stats["contracts"]["total"] == 1
    assert stats["strategies"] == ["clause"] and set(stats["chunking"]) == {"clause"}
    warning = next(r.getMessage() for r in caplog.records if "have no contracts" in
                   r.getMessage())
    assert "dev, test" in warning and "--limit 1" in warning


def test_prepare_data_hash_fallback_split(cfg, whitespace_counter, tmp_path):
    empty = tmp_path / "no_split_files"
    empty.mkdir()
    fallback = deep_merge(cfg, {"paths": {"split_dir": str(empty)}})
    assert prepare_data.main([], cfg=fallback) == 0
    assert read_json(_processed(cfg) / "stats.json")["split_source"] == "hash_fallback"
    assert read_json(_processed(cfg) / "evaluation/splits.json")["split_source"] == \
        "hash_fallback"


def test_prepare_data_missing_inputs_exit_nonzero(cfg, whitespace_counter, tmp_path, caplog):
    missing = deep_merge(cfg, {"paths": {"cuad_json": str(tmp_path / "absent.json")}})
    with caplog.at_level(logging.ERROR):
        assert prepare_data.main([], cfg=missing) == prepare_data.EXIT_INPUT_ERROR
    assert any("absent.json" in r.getMessage() for r in caplog.records)
    assert not _processed(cfg).exists()

    bad_split = tmp_path / "bad_split"
    write_json(bad_split / "test.json", {"data": [{"title": TEST_TITLES[0]}]})  # no train
    invalid = deep_merge(cfg, {"paths": {"split_dir": str(bad_split)}})
    assert prepare_data.main([], cfg=invalid) == prepare_data.EXIT_INPUT_ERROR
    with pytest.raises(SystemExit):
        prepare_data.parse_args(["--limit", "0"])


def test_token_count_stats():
    assert prepare_data.token_count_stats([]) is None
    stats = prepare_data.token_count_stats(list(range(20, 0, -1)))
    assert stats == {"min": 1, "median": 10.5, "p95": 19, "max": 20, "mean": 10.5}


# --------------------------------------------------------------------------- #
# factory loaders: error handling
# --------------------------------------------------------------------------- #

def test_loaders_require_prepared_files(cfg):
    for loader in (factory.load_contracts, factory.load_queries, factory.load_chunks,
                   factory.load_relevance, factory.load_annotation_records):
        with pytest.raises(FileNotFoundError, match="prepare_data.py"):
            loader(cfg)


def test_load_relevance_and_chunks_validate_rows(cfg):
    paths = factory.processed_paths(cfg)
    write_jsonl(paths.contracts, [])
    write_jsonl(paths.queries, [BenchmarkQuery(
        query_id="q1", document_id="doc", display_name="Doc", category="Parties", split="dev",
        cuad_question="?", natural_question="?", is_answerable=False)])
    row = ChunkRelevance(query_id="q1", document_id="doc", chunking_strategy="clause")
    chunk = Chunk(chunk_id="doc_chunk_0000", document_id="doc", display_name="Doc",
                  chunk_index=0, text="x", start_char=0, end_char=1, token_count=1)
    write_jsonl(paths.chunks("clause"), [chunk])
    write_jsonl(paths.relevance("clause"), [row, row])
    factory.write_manifest(cfg, "clause")
    with pytest.raises(ValueError, match="duplicate query_id"):
        factory.load_relevance(cfg, "clause")
    assert factory.load_chunks(cfg) == [chunk]
    assert factory.load_queries(cfg, split="test") == []


def test_loaders_check_the_manifest(prepared):
    cfg, paths = prepared, factory.processed_paths(prepared)
    assert read_json(paths.manifest("clause")) == {
        "strategy": "clause",
        "sha256": {role: file_sha256(path) for role, path in
                   paths.built_from("clause").items()}}
    assert set(paths.built_from("clause")) == set(factory.MANIFEST_ROLES)

    with paths.queries.open("a") as f:     # queries changed: relevance refused, chunks still fine
        f.write("\n")
    with pytest.raises(ValueError, match="queries.jsonl"):
        factory.load_relevance(cfg, "clause")
    assert factory.load_chunks(cfg, "clause")

    with paths.chunks("clause").open("a") as f:     # e.g. an interrupted rewrite
        f.write("\n")
    for loader in (factory.load_chunks, factory.load_relevance):
        with pytest.raises(ValueError, match="chunks_clause.jsonl"):
            loader(cfg, "clause")

    paths.manifest("clause").unlink()
    with pytest.raises(FileNotFoundError, match="manifest_clause.json"):
        factory.load_chunks(cfg, "clause")


# --------------------------------------------------------------------------- #
# scripts/build_index.py
# --------------------------------------------------------------------------- #

class IndexEmbedder(FakeEmbedder):
    device = "cpu"
    fingerprint = {"max_length_passage": 1024, "dtype": "float32"}


@pytest.fixture
def index_env(prepared, monkeypatch) -> tuple[dict, QdrantClient, IndexEmbedder]:
    client = QdrantClient(":memory:")
    embedder = IndexEmbedder()
    monkeypatch.setattr(factory, "build_qdrant", lambda cfg: client)
    monkeypatch.setattr(factory, "build_embedder", lambda cfg: embedder)
    return prepared, client, embedder


def _records(cfg: dict, collection: str) -> list[dict]:
    metrics = Path(cfg["paths"]["outputs_dir"]) / "metrics"
    return [read_json(p) for p in sorted(metrics.glob(f"index_{collection}_*.json"))]


def test_build_index_indexes_chunks_with_whitelisted_payloads(index_env):
    cfg, client, embedder = index_env
    cfg = deep_merge(cfg, {"generation": {"api_key": "sk-unit-test-secret"}})
    chunks = factory.load_chunks(cfg, "clause")
    assert build_index.main([], cfg=cfg) == 0

    (path,) = (Path(cfg["paths"]["outputs_dir"]) / "metrics").glob("index_cuad_clause_*.json")
    assert "sk-unit-test-secret" not in path.read_text()            # config is redacted
    (record,) = _records(cfg, "cuad_clause")
    assert record["points_in_collection"] == len(chunks) == record["input"]["chunks"]
    assert record["stats"]["indexed"] == record["stats"]["embedded"] == len(chunks)
    assert record["stats"]["cached"] == 0
    assert record["strategy"] == "clause" and record["collection"] == "cuad_clause"
    assert record["embedding"]["model"] == cfg["embedding"]["model"]
    assert record["embedding"]["dim"] == DIM
    assert record["embedding_cache"]["entries"] == len(chunks)
    assert set(record["timings_seconds"]) == {"setup", "embed_before_recreate", "indexing",
                                              "total"}
    assert record["git_commit"] and record["timestamp"]
    assert record["config"]["generation"]["api_key"] == "***"
    assert record["batch_size"] == cfg["indexing"]["upsert_batch_size"]

    points, _ = client.scroll("cuad_clause", limit=10_000, with_payload=True)
    assert len(points) == len(chunks)
    by_id = {c.chunk_id: c for c in chunks}
    for point in points:
        assert set(point.payload) <= ALLOWED_PAYLOAD_KEYS            # leakage guard
        assert point.payload["text"] == by_id[point.payload["chunk_id"]].text  # raw text
    embedded = [text for call in embedder.passage_calls for text in call]
    assert len(embedded) == len(chunks)
    assert all(text.startswith("Contract: ") for text in embedded)   # contextual header


def test_build_index_rerun_uses_cache_and_limit(index_env):
    cfg, client, embedder = index_env
    chunks = factory.load_chunks(cfg, "clause")
    assert build_index.main(["--batch-size", "4"], cfg=cfg) == 0
    rerun = build_index.run(cfg, build_index.parse_args([]))
    assert rerun["stats"]["cached"] == rerun["stats"]["indexed"] == len(chunks)
    assert rerun["stats"]["embedded"] == 0
    assert len(embedder.passage_calls) == -(-len(chunks) // 4)   # only the first run embedded
    records = _records(cfg, "cuad_clause")        # a same-second rerun must not overwrite
    assert len(records) == 2 and len({r["run_id"] for r in records}) == 2
    assert records[0]["batch_size"] == 4 or records[1]["batch_size"] == 4

    first_doc = chunks[0].document_id
    limited = build_index.run(cfg, build_index.parse_args(
        ["--limit", "1", "--recreate", "--collection", "small"]))
    expected = sum(c.document_id == first_doc for c in chunks)
    assert limited["points_in_collection"] == limited["input"]["chunks"] == expected
    assert limited["input"]["contracts"] == 1 and limited["limit_contracts"] == 1
    assert client.count("small", exact=True).count == expected


class MissingWeightsEmbedder(IndexEmbedder):
    """Its config is cached (``dim`` works) but its weights are not: the first encode fails."""

    def encode_passages(self, texts: list[str]):
        raise OSError("pytorch_model.bin not found in the local cache")


def test_build_index_recreate_embeds_before_dropping_the_collection(index_env, monkeypatch,
                                                                    caplog):
    cfg, client, _ = index_env
    chunks = factory.load_chunks(cfg, "clause")
    monkeypatch.setattr(factory, "build_embedder", lambda cfg: MissingWeightsEmbedder())
    with caplog.at_level(logging.ERROR):     # no traceback without --recreate either
        assert build_index.main([], cfg=cfg) == build_index.EXIT_INPUT_ERROR
    assert any("pytorch_model.bin" in r.getMessage() and "HF_HUB_OFFLINE" in r.getMessage()
               for r in caplog.records)

    monkeypatch.setattr(factory, "build_embedder", lambda cfg: IndexEmbedder())
    assert build_index.main([], cfg=cfg) == 0
    shutil.rmtree(factory.processed_paths(cfg).embeddings_dir)   # the next run must embed again

    monkeypatch.setattr(factory, "build_embedder", lambda cfg: MissingWeightsEmbedder())
    assert build_index.main(["--recreate"], cfg=cfg) == build_index.EXIT_INPUT_ERROR
    assert client.count("cuad_clause", exact=True).count == len(chunks)   # old index intact

    points_seen_while_embedding = []

    class WatchingEmbedder(IndexEmbedder):
        def encode_passages(self, texts: list[str]):
            points_seen_while_embedding.append(client.count("cuad_clause", exact=True).count)
            return super().encode_passages(texts)

    monkeypatch.setattr(factory, "build_embedder", lambda cfg: WatchingEmbedder())
    record = build_index.run(cfg, build_index.parse_args(["--recreate"]))
    assert set(points_seen_while_embedding) == {len(chunks)}   # every encode before the drop
    assert record["stats"]["embedded"] == len(chunks) and record["stats"]["cached"] == 0
    assert record["stats"]["indexed"] == record["points_in_collection"] == len(chunks)
    assert set(record["timings_seconds"]) == {"setup", "embed_before_recreate", "indexing",
                                              "total"}


def test_first_documents():
    def chunk(doc: str, i: int) -> Chunk:
        return Chunk(chunk_id=f"{doc}_chunk_{i:04d}", document_id=doc, display_name=doc,
                     chunk_index=i, text="x", start_char=0, end_char=1, token_count=1)

    chunks = [chunk("a", 0), chunk("a", 1), chunk("b", 0), chunk("c", 0)]
    assert build_index.first_documents(chunks, None) == chunks
    assert build_index.first_documents(chunks, 2) == chunks[:3]
    assert build_index.first_documents(chunks, 10) == chunks


def test_build_index_missing_chunks_exits_nonzero(cfg, caplog):
    with caplog.at_level(logging.ERROR):
        assert build_index.main([], cfg=cfg) == build_index.EXIT_INPUT_ERROR
    assert any("prepare_data.py" in r.getMessage() for r in caplog.records)


def test_build_index_unreachable_qdrant_exits_nonzero(prepared, monkeypatch, caplog):
    offline = deep_merge(prepared, {"qdrant": {"url": "http://127.0.0.1:9"}})
    # a real client on a closed port; no background version-check thread
    monkeypatch.setattr(factory, "build_qdrant", lambda cfg: QdrantClient(
        url=cfg["qdrant"]["url"], check_compatibility=False))
    with caplog.at_level(logging.ERROR):
        code = build_index.main([], cfg=offline)
    assert code == build_index.EXIT_QDRANT_UNREACHABLE
    assert any("Qdrant is unreachable at http://127.0.0.1:9" in r.getMessage()
               for r in caplog.records)


def test_build_index_schema_mismatch_exits_nonzero(index_env, caplog):
    cfg, client, _ = index_env
    create_collection(client, "cuad_clause", dense_dim=DIM + 1)
    with caplog.at_level(logging.ERROR):
        assert build_index.main([], cfg=cfg) == build_index.EXIT_INPUT_ERROR
    assert any("recreate" in r.getMessage() for r in caplog.records)
    assert build_index.main(["--recreate"], cfg=cfg) == 0

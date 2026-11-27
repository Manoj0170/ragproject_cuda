"""scripts/evaluate_retriever.py, scripts/run_ablations.py and scripts/evaluate_rag.py.

Offline and fast: processed files in tmp_path, qdrant ":memory:" collections indexed with the
fake bag-of-words embedder, a fake reranker, and a scripted LLM behind the real response
cache (the factory builders are monkeypatched). No model weights, network or DeepSeek calls.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import evaluate_rag, evaluate_retriever, run_ablations
from src import factory
from src.chunking.chunk_utils import make_chunk_id
from src.config import deep_merge, load_config
from src.data.schemas import BenchmarkQuery, Chunk, ChunkRelevance, ContractDocument
from src.generation.deepseek_client import DeepSeekAccountError, DeepSeekClient
from src.generation.prompts import ANSWER_SYSTEM_PROMPT
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.io import read_json, read_jsonl, write_jsonl
from src.vectorstore.collection import create_collection
from src.vectorstore.indexer import index_chunks
from src.vectorstore.qdrant_client import get_client
from tests.test_evaluator import FakeLLM, responder, supported
from tests.test_retrieval import (
    ACME,
    CONTRACTS,
    DIM,
    GLOBEX,
    FakeEmbedder,
    FakeReranker,
    make_chunks,
)

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

FAKE_KEY = "sk-test-FAKE-eval-scripts-0123456789abcdef"
STYLE = "natural_with_contract"
SPLIT_OF = {ACME: "dev", GLOBEX: "test"}
# query_id -> (document, category, natural question, index of the relevant clause or None)
QUERIES = {
    "acme_law": (ACME, "Governing Law", "Which state laws govern the agreement?", 1),
    "acme_term": (ACME, "Termination", "How can a party terminate with written notice?", 2),
    "acme_conf": (ACME, "Confidentiality", "Which formula must be kept confidential?", 3),
    "acme_audit": (ACME, "Audit Rights", "May a party audit the books of the other?", None),
    "globex_law": (GLOBEX, "Governing Law", "Which state laws govern the agreement?", 1),
    "globex_term": (GLOBEX, "Termination", "When may the licensor terminate the license?", 2),
    "globex_audit": (GLOBEX, "Audit Rights", "May a party audit the books of the other?", None),
}
DEV_ANSWERABLE = {"acme_law", "acme_term", "acme_conf"}
TEST_ANSWERABLE = {"globex_law", "globex_term"}
ROW_COUNTS = {"modes": 4, "topk": 4, "query_style": 12, "scope": 8}


# --------------------------------------------------------------------------- #
# processed data, collections and fakes
# --------------------------------------------------------------------------- #

def benchmark_queries() -> list[BenchmarkQuery]:
    texts = {doc: [text for _, text in sections] for doc, (_, sections) in CONTRACTS.items()}
    return [BenchmarkQuery(
        query_id=qid, document_id=doc, display_name=CONTRACTS[doc][0], category=category,
        split=SPLIT_OF[doc], natural_question=natural, is_answerable=clause is not None,
        cuad_question=f'Highlight the parts (if any) of this contract related to "{category}" '
                      "that should be reviewed by a lawyer.",
        annotation_ids=[] if clause is None else [f"{qid}__0"],
        answer_texts=[] if clause is None else [texts[doc][clause]])
        for qid, (doc, category, natural, clause) in QUERIES.items()]


def relevance_rows(strategy: str) -> list[ChunkRelevance]:
    rows = []
    for qid, (doc, _, _, clause) in QUERIES.items():
        index = clause if strategy == "clause" or clause is None else clause // 2
        relevant = [] if index is None else [make_chunk_id(doc, index)]
        rows.append(ChunkRelevance(query_id=qid, document_id=doc, chunking_strategy=strategy,
                                   relevant_chunk_ids=relevant, span_containing_chunk_ids=relevant))
    return rows


def write_processed(cfg: dict) -> None:
    paths = factory.processed_paths(cfg)
    write_jsonl(paths.contracts, [
        ContractDocument(document_id=doc, title=name, display_name=name,
                         raw_text="\n\n".join(t for _, t in sections),
                         normalized_text="\n\n".join(t for _, t in sections))
        for doc, (name, sections) in CONTRACTS.items()])
    write_jsonl(paths.queries, benchmark_queries())
    write_jsonl(paths.chunks("clause"), make_chunks())
    write_jsonl(paths.relevance("clause"), relevance_rows("clause"))
    factory.write_manifest(cfg, "clause")


def index_collection(client, name: str, chunks: list[Chunk]) -> None:
    create_collection(client, name, dense_dim=DIM)
    index_chunks(client, name, chunks, FakeEmbedder(), cache=None, contextual_header=True,
                 show_progress=False)


def question(qid: str, style: str = STYLE) -> str:
    return next(q for q in benchmark_queries() if q.query_id == qid).question_for(style)


class CountingLeg:
    """Wraps a dense or sparse leg and records ``(top_k, document_id)`` per search."""

    def __init__(self, leg, state: SimpleNamespace) -> None:
        self.leg = leg
        self.state = state
        self.calls: list[tuple[int, str | None]] = []

    def search(self, query, top_k: int, document_id: str | None = None):
        if self.state.interrupt_on_filter and document_id is not None:
            raise KeyboardInterrupt
        self.calls.append((top_k, document_id))
        return self.leg.search(query, top_k, document_id)


@pytest.fixture
def cfg(tmp_path: Path) -> dict:
    config = deep_merge(load_config(), {
        "paths": {"processed_dir": str(tmp_path / "processed"),
                  "outputs_dir": str(tmp_path / "outputs")},
        "qdrant": {"url": ":memory:", "api_key": None},
        "retrieval": {"mode": "hybrid", "use_reranker": True, "dense_top_k": 6,
                      "sparse_top_k": 6, "fused_top_k": 5, "rerank_top_k": 3},
        "reranker": {"cache_dir": str(tmp_path / "rerank_cache")},
        "generation": {"api_key": FAKE_KEY, "cache_dir": str(tmp_path / "llm_cache")},
        "logging": {"log_queries": False},
    })
    write_processed(config)
    return config


@pytest.fixture
def env(cfg: dict, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Factory builders patched to fakes over an in-memory ``cuad_clause`` collection."""
    client = get_client(":memory:")
    index_collection(client, "cuad_clause", make_chunks())
    state = SimpleNamespace(cfg=cfg, client=client, embedder=FakeEmbedder(), rerankers=[],
                            legs=[], interrupt_on_filter=False, llm=FakeLLM(responder()))
    real_build_retriever = factory.build_retriever

    def build_reranker(cfg: dict, cached: bool = True) -> FakeReranker:
        state.rerankers.append(FakeReranker())
        return state.rerankers[-1]

    def build_retriever(*args, **kwargs) -> HybridRetriever:
        retriever = real_build_retriever(*args, **kwargs)
        retriever.dense = CountingLeg(retriever.dense, state)
        retriever.sparse = CountingLeg(retriever.sparse, state)
        state.legs.append((retriever.dense, retriever.sparse))
        return retriever

    monkeypatch.setattr(factory, "build_qdrant", lambda cfg: client)
    monkeypatch.setattr(factory, "build_embedder", lambda cfg: state.embedder)
    monkeypatch.setattr(factory, "build_reranker", build_reranker)
    monkeypatch.setattr(factory, "build_retriever", build_retriever)
    monkeypatch.setattr(DeepSeekClient, "from_config",
                        classmethod(lambda cls, generation_cfg, client=None: state.llm))
    return state


def outputs(cfg: dict) -> Path:
    return Path(cfg["paths"]["outputs_dir"])


def metrics_files(cfg: dict) -> list[Path]:
    return sorted((outputs(cfg) / "metrics").glob("*.json"))


def only_run(cfg: dict) -> dict:
    (path,) = metrics_files(cfg)
    return read_json(path)


def predictions(cfg: dict, run: dict) -> list[dict]:
    return read_jsonl(outputs(cfg) / "predictions" / f"{run['run_id']}.jsonl")


def ablation_report(cfg: dict) -> tuple[dict, str]:
    (path,) = metrics_files(cfg)
    return read_json(path), path.with_suffix(".md").read_text(encoding="utf-8")


def md_section(md: str, title: str) -> str:
    return md.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


# --------------------------------------------------------------------------- #
# evaluate_retriever
# --------------------------------------------------------------------------- #

def test_evaluate_retriever_defaults_come_from_config(env, capsys):
    assert evaluate_retriever.main([], env.cfg) == 0

    run = only_run(env.cfg)
    assert (run["mode"], run["reranked"], run["split"], run["scope"], run["query_style"],
            run["strategy"]) == ("hybrid", True, "dev", "global", STYLE, "clause")
    assert run["run_id"].startswith(f"retrieval_hybrid_rerank_global_dev_{STYLE}_clause_")
    assert run["metrics"]["settings"]["ks"] == [1, 3, 5, 10]
    assert run["metrics"]["settings"]["retrieval_depth"] == 10
    expected_extra = {"script": "evaluate_retriever", "final": False, "split": "dev",
                      "collection": "cuad_clause", "k_values": [1, 3, 5, 10],
                      "limit": None}
    assert {key: run["extra"][key] for key in expected_extra} == expected_extra
    assert run["extra"]["points_in_collection"] == len(make_chunks())
    assert run["extra"]["rerank_cache"] == {"enabled": False, "hits": None, "misses": None,
                                            "untimed_queries": 0}
    records = predictions(env.cfg, run)
    assert {r["query_id"] for r in records} == DEV_ANSWERABLE
    assert all(len(r["rrf_ids"]) == 5 and len(r["reranked_ids"]) == 5 for r in records)
    ((dense, sparse),) = env.legs
    assert {doc for _, doc in dense.calls + sparse.calls} == {None}    # global: no gold filter

    out = capsys.readouterr().out
    for label in ("Recall@K", "Span Hit@K", "Document Hit@K", "MRR", "nDCG@10", "Latency (ms)",
                  f"Run file: {metrics_files(env.cfg)[0]}"):
        assert label in out
    assert f"| 5 | {run['metrics']['recall@5']:.3f}" in re.sub(r" +", " ", out)
    assert all(FAKE_KEY not in p.read_text() for p in outputs(env.cfg).rglob("*.json*"))


@pytest.mark.parametrize(("split", "expected"),
                         [("test", TEST_ANSWERABLE), ("all", DEV_ANSWERABLE | TEST_ANSWERABLE)])
def test_evaluate_retriever_needs_final_for_test_contracts(env, caplog, split, expected):
    assert evaluate_retriever.main(["--split", split], env.cfg) == 2
    assert "--final" in caplog.text
    assert metrics_files(env.cfg) == [] and env.embedder.query_calls == []

    assert evaluate_retriever.main(["--split", split, "--final"], env.cfg) == 0
    run = only_run(env.cfg)
    assert run["extra"]["final"] is True and run["extra"]["split"] == split
    assert run["split"] == (None if split == "all" else split)
    assert {r["query_id"] for r in predictions(env.cfg, run)} == expected


def test_evaluate_retriever_options(env):
    args = ["--mode", "sparse", "--reranker", "false", "--k-values", "2", "1", "--limit", "2",
            "--query-style", "cuad_original"]
    assert evaluate_retriever.main(args, env.cfg) == 0

    run = only_run(env.cfg)
    settings = run["metrics"]["settings"]
    assert (settings["mode"], settings["reranked"], settings["ks"], settings["limit"]) == (
        "sparse", False, [1, 2], 2)
    assert run["metrics"]["counts"]["n_evaluated"] == 2 and "recall@2" in run["metrics"]
    assert run["run_id"].startswith("retrieval_sparse_norerank_global_dev_cuad_original_clause"
                                    "_limit2_")
    records = predictions(env.cfg, run)
    assert all(r["question"].startswith("Highlight the parts") for r in records)
    assert all(r["dense_ids"] == [] and r["reranked_ids"] == [] for r in records)
    assert env.rerankers == []                                   # no reranker was built


def test_evaluate_retriever_contract_scope_filters_to_the_gold_contract(env):
    assert evaluate_retriever.main(["--scope", "contract"], env.cfg) == 0
    records = predictions(env.cfg, only_run(env.cfg))
    assert all(set(r["retrieved_document_ids"]) == {r["document_id"]} for r in records)
    ((dense, _),) = env.legs
    assert {doc for _, doc in dense.calls} == {ACME}


@pytest.mark.parametrize("argv", [["--reranker", "maybe"], ["--k-values", "0"],
                                  ["--limit", "-1"], ["--split", "validation"],
                                  ["--mode", "bm25"]])
def test_evaluate_retriever_rejects_bad_arguments(argv):
    with pytest.raises(SystemExit) as exc:
        evaluate_retriever.parse_args(argv)
    assert exc.value.code == 2


def test_evaluate_retriever_input_errors(env, monkeypatch, caplog):
    assert evaluate_retriever.main(["--collection", "missing"], env.cfg) == 2
    assert "'missing' does not exist" in caplog.text
    create_collection(env.client, "empty", dense_dim=DIM)
    assert evaluate_retriever.main(["--collection", "empty"], env.cfg) == 2
    assert "'empty' is empty" in caplog.text

    class Unreachable:
        def get_collections(self):
            raise ConnectionError("connection refused")

    monkeypatch.setattr(factory, "build_qdrant", lambda cfg: Unreachable())
    assert evaluate_retriever.main([], env.cfg) == 3
    factory.processed_paths(env.cfg).queries.unlink()
    assert evaluate_retriever.main([], env.cfg) == 2
    assert "prepare_data.py" in caplog.text
    assert metrics_files(env.cfg) == []


# --------------------------------------------------------------------------- #
# run_ablations: shared legs
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("depths", [(6, 6, 5, 3), (3, 7, 4, 2)])
def test_shared_leg_retriever_replays_hybrid_retriever(depths):
    client = get_client(":memory:")
    index_collection(client, "chunks", make_chunks())
    dense_top_k, sparse_top_k, fused_top_k, rerank_top_k = depths
    retrieval_cfg = {"dense_top_k": dense_top_k, "sparse_top_k": sparse_top_k,
                     "fused_top_k": fused_top_k, "rerank_top_k": rerank_top_k, "rrf_k": 60,
                     "rrf_weights": {"dense": 1.0, "sparse": 0.5}}
    hybrid = HybridRetriever(FakeEmbedder(), client, "chunks", reranker=FakeReranker(),
                             retrieval_cfg=retrieval_cfg)
    shared = run_ablations.SharedLegRetriever(hybrid)

    for text in ("Which state laws govern the ACME agreement?", "terminate license breach",
                 "the of and"):
        for document_id in (None, ACME):
            for mode in ("dense", "sparse", "hybrid"):
                for use_reranker in (False, True):
                    for top_k in (None, 0, 1, 3, 10):
                        args = (text, mode, use_reranker, top_k, document_id)
                        expected, actual = hybrid.retrieve(*args), shared.retrieve(*args)
                        assert (actual.model_dump(exclude={"latency_ms"})
                                == expected.model_dump(exclude={"latency_ms"}))
                        idle = {s for s, ms in expected.latency_ms.items() if ms == 0.0}
                        assert {s for s, ms in actual.latency_ms.items() if ms == 0.0} == idle
                        latency = actual.latency_ms
                        assert latency["total"] == pytest.approx(
                            sum(ms for s, ms in latency.items() if s != "total"))

    with pytest.raises(ValueError, match="mode"):
        shared.retrieve("agreement", mode="bm25", use_reranker=False)
    with pytest.raises(ValueError, match="top_k"):
        shared.retrieve("agreement", top_k=-1)
    no_reranker = HybridRetriever(FakeEmbedder(), client, "chunks", retrieval_cfg=retrieval_cfg)
    with pytest.raises(ValueError, match="no reranker"):
        run_ablations.SharedLegRetriever(no_reranker).retrieve("agreement")


def test_ablations_compute_legs_and_rerank_once_per_query(env, cfg):
    assert run_ablations.main(["--which", "modes,topk"], cfg) == 0

    questions = sorted(question(qid) for qid in DEV_ANSWERABLE)
    assert sorted(call[0] for call in env.embedder.query_calls) == questions
    ((dense, sparse),) = env.legs
    assert len(dense.calls) == len(sparse.calls) == len(questions)
    assert {top_k for top_k, _ in dense.calls + sparse.calls} == {6}
    (reranker,) = env.rerankers
    assert sorted(call[0] for call in reranker.calls) == questions
    assert all(top_k == len(candidates) == 5 for _, candidates, top_k in reranker.calls)

    report, _ = ablation_report(cfg)
    modes, topk = report["groups"]["modes"], report["groups"]["topk"]
    assert [row["config"] for row in modes["rows"]] == [
        "A dense_only", "B sparse_only", "C hybrid_rrf", "D hybrid_rrf_rerank"]
    assert [row["k"] for row in topk["rows"]] == [1, 3, 5, 10]
    assert len(report["evaluations"]) == 4                  # topk reused evaluation D
    assert {row["evaluation"] for row in topk["rows"]} == {modes["rows"][3]["evaluation"]}

    # the derived traces are exactly what HybridRetriever returns
    direct = HybridRetriever(FakeEmbedder(), env.client, "cuad_clause", reranker=FakeReranker(),
                             retrieval_cfg=cfg["retrieval"])
    for row in modes["rows"]:
        entry = report["evaluations"][row["evaluation"]]
        config = entry["configuration"]
        run = read_json(entry["run_file"])
        for record in read_jsonl(Path(entry["run_file"]).parents[1] / "predictions"
                                 / f"{run['run_id']}.jsonl"):
            result = direct.retrieve(record["question"], config["mode"],
                                     config["use_reranker"], top_k=10)
            for key, stage in (("retrieved_chunk_ids", result.chunks),
                               ("dense_ids", result.dense_results),
                               ("sparse_ids", result.sparse_results),
                               ("rrf_ids", result.rrf_results),
                               ("reranked_ids", result.reranked_results)):
                assert record[key] == [chunk.chunk_id for chunk in stage]
            assert set(record["latency_ms"]) == set(result.latency_ms)


def test_ablations_report_every_requested_group_from_the_runs(env, cfg):
    assert run_ablations.main([], cfg) == 0

    report, md = ablation_report(cfg)
    assert (report["status"], report["split"], report["final"], report["strategy"]) == (
        "complete", "dev", False, "clause")
    assert report["git_commit"] and report["query_counts"]["n_evaluated"] == 3
    assert report["collections"] == {"clause": "cuad_clause"}
    for text in ("Split: dev (final run: no)", f"Git commit: {report['git_commit']}",
                 "Query counts (base variant): 3 evaluated"):
        assert text in md
    assert list(report["groups"]) == list(run_ablations.GROUPS)
    for name, group in report["groups"].items():
        assert group["status"] == "complete" and len(group["rows"]) == ROW_COUNTS[name]
        table = [line for line in md_section(md, run_ablations.GROUP_TITLES[name]).splitlines()
                 if line.startswith("|")]
        assert len(table) == len(group["rows"]) + 2
        assert [cell.strip() for cell in table[0].strip("|").split("|")] == [
            header for _, header in group["columns"]]
        for row in group["rows"]:                      # every cell comes from a run file
            run = read_json(report["evaluations"][row["evaluation"]]["run_file"])
            metrics = run["metrics"]
            assert row["n"] == run["counts"]["n_evaluated"]
            for key in run_ablations.SUMMARY_KEYS:
                if key in row:
                    assert row[key] == metrics[key]
            if name == "topk":
                assert row["recall"] == metrics[f"recall@{row['k']}"]
                assert row["retrieval_latency_mean_ms"] == metrics["latency_ms"]["total"]["mean"]
    contract_rows = [r for r in report["groups"]["scope"]["rows"] if r["scope"] == "contract"]
    assert {r["document_hit@5"] for r in contract_rows} == {1.0}

    # shared work: 9 distinct questions embedded once; legs and rerank once per variant query
    assert len(env.embedder.query_calls) == 9
    assert len(env.legs) == 4 and all(len(leg.calls) == 3 for pair in env.legs for leg in pair)
    assert len(env.rerankers[0].calls) == 12


def test_ablations_refuse_test_split_without_final(env, cfg, caplog):
    assert run_ablations.main(["--split", "test"], cfg) == 2
    assert "--final" in caplog.text and metrics_files(cfg) == []
    assert env.embedder.query_calls == []

    assert run_ablations.main(["--split", "test", "--final", "--which", "modes"], cfg) == 0
    report, md = ablation_report(cfg)
    assert report["split"] == "test" and report["final"] is True
    assert report["query_counts"]["n_evaluated"] == len(TEST_ANSWERABLE)
    assert "final run: yes" in md


def test_ablations_keep_finished_groups_when_interrupted(env, cfg):
    env.interrupt_on_filter = True       # the contract-scoped variant is interrupted
    assert run_ablations.main(["--which", "modes,scope"], cfg) == run_ablations.EXIT_INTERRUPTED

    report, md = ablation_report(cfg)
    assert report["status"] == "interrupted" and report["error"].startswith("KeyboardInterrupt")
    assert report["groups"]["modes"]["status"] == "complete"
    assert len(report["groups"]["modes"]["rows"]) == 4
    assert report["groups"]["scope"]["status"] == "interrupted"
    assert "| A dense_only" in md_section(md, run_ablations.GROUP_TITLES["modes"])
    assert "_Interrupted_" in md_section(md, run_ablations.GROUP_TITLES["scope"])


def test_ablations_topk_answer_quality_uses_the_top_k_chunks(env, cfg, caplog):
    law = question("acme_law")
    env.llm = FakeLLM(responder(answers={
        law: supported("governed by the laws of the State of Delaware",
                       [make_chunk_id(ACME, 1)])}))
    args = ["--which", "topk", "--with-generation", "--generation-sample", "2"]

    cfg["generation"]["api_key"] = None
    assert run_ablations.main(args, cfg) == 2
    assert "DEEPSEEK_API_KEY" in caplog.text and env.llm.calls == [] and metrics_files(cfg) == []

    cfg["generation"]["api_key"] = FAKE_KEY
    assert run_ablations.main(args, cfg) == 0
    report, md = ablation_report(cfg)
    topk = report["groups"]["topk"]
    assert report["with_generation"] and report["models"]["llm"] == cfg["generation"]["model"]
    for row in topk["rows"]:
        run = read_json(report["evaluations"][row["rag_evaluation"]]["run_file"])
        generation = run["metrics"]["generation"]
        assert row["n_generated"] == generation["n"] == 2
        assert run["metrics"]["settings"]["max_context_chunks"] == row["k"]
        for key in run_ablations.ANSWER_KEYS:
            assert row[key] == generation[key]
    # each answer prompt shows exactly K sources; with only 5 fused candidates the K=10 prompts
    # repeat the K=5 ones, so the response cache serves them without calling the LLM
    shown = sorted(len(re.findall(r"^SOURCE \d+$", prompt, flags=re.MULTILINE))
                   for prompt in env.llm.prompts(ANSWER_SYSTEM_PROMPT))
    assert shown == [1, 1, 3, 3, 5, 5]
    k10 = read_json(report["evaluations"][topk["rows"][-1]["rag_evaluation"]]["run_file"])
    assert k10["metrics"]["llm_usage"]["cache"]["generator"] == {"hits": 2, "misses": 0}
    # generation reused the cached retrieval: no extra embedding, legs or reranking
    assert len(env.embedder.query_calls) == 3 and len(env.rerankers[0].calls) == 3
    assert topk["estimated_cost_usd"] == evaluate_rag.estimate_cost_usd(
        topk["llm_usage_totals"], cfg["generation"]["model"])
    assert "| K | Recall@K" in re.sub(r" +", " ", md) and "Correctness (0-4)" in md
    assert all(FAKE_KEY not in p.read_text() for p in outputs(cfg).rglob("*.*"))


def test_ablations_which_is_validated():
    assert run_ablations.parse_args(["--which", "scope, modes,scope"]).which == ("scope", "modes")
    for bad in ("modes,bogus", ","):
        with pytest.raises(SystemExit):
            run_ablations.parse_args(["--which", bad])


# --------------------------------------------------------------------------- #
# evaluate_rag
# --------------------------------------------------------------------------- #

def test_evaluate_rag_requires_the_api_key(env, caplog):
    env.cfg["generation"]["api_key"] = None
    assert evaluate_rag.main([], env.cfg) == 2
    assert "DEEPSEEK_API_KEY is not set" in caplog.text
    assert env.llm.calls == [] and env.embedder.query_calls == [] and metrics_files(env.cfg) == []


def test_evaluate_rag_writes_the_run_and_prints_the_summary(env, capsys):
    env.llm = FakeLLM(responder(answers={
        question("acme_law"): supported("governed by the laws of the State of Delaware",
                                        [make_chunk_id(ACME, 1)])}))
    args = ["--sample", "3", "--include-unanswerable-fraction", "0.34", "--judge", "true"]
    assert evaluate_rag.main(args, env.cfg) == 0

    run = only_run(env.cfg)
    assert run["run_id"].startswith(f"rag_hybrid_rerank_global_dev_{STYLE}_clause_n3_")
    generation, usage = run["metrics"]["generation"], run["metrics"]["llm_usage"]
    assert (generation["n"], generation["n_answerable"], generation["n_unanswerable"]) == (3, 2, 1)
    for key in ("exact_match", "token_f1", "cuad_jaccard_match", "semantic_similarity",
                "correctness_mean", "correctness_labels", "faithfulness_mean",
                "hallucination_rate", "abstention_accuracy", "invalid_citation_rate"):
        assert key in generation
    assert generation["semantic_similarity"] is not None
    assert usage["usage_totals"]["calls"] == len(env.llm.calls) > 0
    extra = run["extra"]
    assert (extra["final"], extra["judge"], extra["sample"], extra["split"]) == (
        False, True, 3, "dev")
    assert extra["include_unanswerable_fraction"] == 0.34
    assert extra["estimated_cost_usd"] == evaluate_rag.estimate_cost_usd(
        usage["usage_totals"], "deepseek-flash")
    assert sum(extra["correctness_score_distribution"].values()) == \
        generation["n_correctness_judged"]
    records = predictions(env.cfg, run)
    assert {r["query_id"] for r in records} <= DEV_ANSWERABLE | {"acme_audit"}

    out = capsys.readouterr().out
    for label in ("Exact match", "Token F1", "CUAD Jaccard match", "Semantic similarity",
                  "Correctness mean (0-4)", "Correctness scores", "Faithfulness mean (0-4)",
                  "Hallucination rate", "Abstention accuracy", "Invalid citation rate",
                  "LLM usage", "LLM cache", "Estimated cost", "Recall@K", "Run file:"):
        assert label in out
    assert FAKE_KEY not in out
    assert all(FAKE_KEY not in p.read_text() for p in outputs(env.cfg).rglob("*.json*"))


def test_evaluate_rag_final_guard_and_judge_off(env, caplog):
    assert evaluate_rag.main(["--split", "test"], env.cfg) == 2
    assert "--final" in caplog.text and env.llm.calls == []

    assert evaluate_rag.main(["--judge", "false", "--sample", "2"], env.cfg) == 0
    assert {call["system"] for call in env.llm.calls} == {ANSWER_SYSTEM_PROMPT}
    run = only_run(env.cfg)
    assert run["extra"]["judge"] is False
    assert all(r["correctness"] is None and r["faithfulness"] is None
               for r in predictions(env.cfg, run))


def test_evaluate_rag_stops_when_deepseek_refuses_the_account(env, caplog):
    refused = DeepSeekAccountError("insufficient DeepSeek balance (HTTP 402)", 402)
    env.llm = FakeLLM(responder(answers={question(qid): refused for qid in DEV_ANSWERABLE}))
    assert evaluate_rag.main(["--sample", "1"], env.cfg) == evaluate_rag.EXIT_LLM_ERROR
    assert "insufficient DeepSeek balance" in caplog.text and metrics_files(env.cfg) == []


def test_estimate_cost_usd_uses_the_research_prices():
    cost = evaluate_rag.estimate_cost_usd({
        "calls": 3, "prompt_tokens": 1_500_000, "prompt_cache_hit_tokens": 1_000_000,
        "prompt_cache_miss_tokens": 400_000, "completion_tokens": 250_000, "latency_ms": 9.0},
        "deepseek-flash")
    # 1M hit * 0.006 + (400k + 100k unreported) miss * 0.30 + 250k * 1.20 per 1M tokens
    assert cost["peak_usd"] == pytest.approx(0.456)
    assert cost["off_peak_usd"] == pytest.approx(0.228)
    assert cost["priced_tokens"]["prompt_cache_miss_tokens"] == 500_000
    assert evaluate_rag.estimate_cost_usd(None, "deepseek-flash") is None
    assert json.loads(json.dumps(cost)) == cost

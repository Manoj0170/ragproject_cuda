"""Offline tests for BGE-M3 embeddings, sparse helpers and the embedding cache.

The embedder runs on a tiny random XLM-RoBERTa with a fake whitespace tokenizer (numeric
words are token ids), so no weights are downloaded. The slow test uses the real model.
"""
from __future__ import annotations

import hashlib
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from qdrant_client import models
from transformers import XLMRobertaConfig, XLMRobertaModel

from src.embeddings import embedding_cache, sparse_utils
from src.embeddings.bge_m3 import BGEM3Embedder, resolve_device
from src.embeddings.embedding_cache import EmbeddingCache, cache_key, slugify
from src.embeddings.sparse_utils import SparseVector, lexical_score, prune, to_qdrant
from src.embeddings.types import EmbeddingOutput

HIDDEN = 32
CLS, PAD, EOS, UNK = 0, 1, 2, 3
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")


class FakeTokenizer:
    """Whitespace tokenizer: numeric words are their own ids, anything else is <unk>."""

    cls_token_id, pad_token_id, eos_token_id, unk_token_id = CLS, PAD, EOS, UNK

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, texts, padding, truncation, max_length, return_tensors):
        assert padding is True and truncation is True and return_tensors == "pt"
        self.calls.append({"texts": list(texts), "max_length": max_length})
        rows = [[CLS] + [int(w) if w.isdigit() else UNK for w in t.split()][:max_length - 2]
                + [EOS] for t in texts]
        width = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), width), PAD, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for r, row in enumerate(rows):
            input_ids[r, :len(row)] = torch.tensor(row)
            attention_mask[r, :len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def tiny_model() -> XLMRobertaModel:
    torch.manual_seed(0)
    config = XLMRobertaConfig(vocab_size=400, hidden_size=HIDDEN, num_hidden_layers=2,
                              num_attention_heads=2, intermediate_size=64,
                              max_position_embeddings=256, pad_token_id=PAD,
                              bos_token_id=CLS, eos_token_id=EOS)
    return XLMRobertaModel(config)


def constant_head(bias: float = 1.0, weight_index: int | None = None) -> torch.nn.Linear:
    """Sparse head with zero weights and a bias, optionally reading one hidden coordinate."""
    head = torch.nn.Linear(HIDDEN, 1)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(bias)
        if weight_index is not None:
            head.weight[0, weight_index] = 1.0
    return head


def make_embedder(head: torch.nn.Module | None = None, model: XLMRobertaModel | None = None,
                  tokenizer: FakeTokenizer | None = None, **kwargs) -> BGEM3Embedder:
    params = {"device": "cpu", "batch_size": 2, "max_length_passage": 64,
              "max_length_query": 8, **kwargs}
    return BGEM3Embedder("tiny/xlmr", model=model if model is not None else tiny_model(),
                         tokenizer=tokenizer if tokenizer is not None else FakeTokenizer(),
                         sparse_linear=head if head is not None else constant_head(),
                         **params)


def install_loader_stubs(monkeypatch, model: XLMRobertaModel, tokenizer: FakeTokenizer,
                         head_path=None) -> dict[str, object]:
    """Stub the transformers / hub loaders; returns a record of what was requested."""
    import huggingface_hub
    import transformers

    loaded: dict[str, object] = {}

    def model_from_pretrained(name, **kwargs):
        loaded["model"] = (name, kwargs)
        return model.to(dtype=kwargs["dtype"])  # honours the dtype kwarg like the real loader

    def tokenizer_from_pretrained(name, **kwargs):
        loaded["tokenizer"] = name
        return tokenizer

    def fake_download(repo_id, filename):
        loaded["download"] = (repo_id, filename)
        if head_path is None:
            raise AssertionError("the sparse head must not be downloaded")
        return str(head_path)

    monkeypatch.setattr(transformers, "AutoModel",
                        SimpleNamespace(from_pretrained=model_from_pretrained))
    monkeypatch.setattr(transformers, "AutoTokenizer",
                        SimpleNamespace(from_pretrained=tokenizer_from_pretrained))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    return loaded


# --------------------------------------------------------------------------- sparse_utils

def test_lexical_score_is_dot_product_over_shared_ids():
    q = SparseVector([1, 5, 9], [0.5, 0.2, 1.0])
    d = SparseVector([5, 9, 12, 40], [0.3, 0.4, 2.0, 1.0])
    assert lexical_score(q, d) == pytest.approx(0.2 * 0.3 + 1.0 * 0.4)
    assert lexical_score(d, q) == pytest.approx(lexical_score(q, d))
    assert lexical_score(q, SparseVector([2, 3], [1.0, 1.0])) == 0.0
    assert lexical_score(SparseVector(), d) == 0.0


def test_to_qdrant_passes_python_types(monkeypatch):
    v = SparseVector([np.int64(7), np.int64(3)], [np.float32(0.25), np.float32(1.5)])
    out = to_qdrant(v)
    assert isinstance(out, models.SparseVector)
    assert out.indices == [7, 3] and out.values == [0.25, 1.5]
    # qdrant's pydantic model coerces numpy scalars itself, so inspect what it is given
    received: dict[str, list] = {}
    monkeypatch.setattr(sparse_utils, "models",
                        SimpleNamespace(SparseVector=lambda **kwargs: received.update(kwargs)))
    to_qdrant(v)
    assert [type(i) for i in received["indices"]] == [int, int]
    assert [type(w) for w in received["values"]] == [float, float]


def test_prune_min_weight_top_k_and_ties():
    v = SparseVector([10, 4, 7, 2, 9], [0.1, 0.5, 0.5, 0.0, 0.9])
    assert prune(v) == SparseVector([10, 4, 7, 9], [0.1, 0.5, 0.5, 0.9])
    assert prune(v, min_weight=0.2) == SparseVector([4, 7, 9], [0.5, 0.5, 0.9])
    # top-2 keeps 0.9 and the tied 0.5 with the smaller id (4), in input order
    assert prune(v, top_k=2) == SparseVector([4, 9], [0.5, 0.9])
    assert prune(v, top_k=0) == SparseVector()
    assert prune(v, top_k=10) == prune(v)
    with pytest.raises(ValueError):
        prune(v, top_k=-1)


# --------------------------------------------------------------------------- bge_m3

def test_resolve_device_priority(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto") == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cuda:1") == "cuda:1"


def test_fp16_only_off_cpu_and_fingerprint():
    assert BGEM3Embedder("m", device="cpu", use_fp16=True).dtype == torch.float32
    assert BGEM3Embedder("m", device="cpu:0", use_fp16=True).dtype == torch.float32
    on_mps = BGEM3Embedder("m", device="mps", use_fp16=True, max_length_passage=512)
    assert on_mps.dtype == torch.float16
    assert on_mps.fingerprint == {"max_length_passage": 512, "dtype": "float16"}
    assert BGEM3Embedder("m", device="mps", use_fp16=False).fingerprint == {
        "max_length_passage": 1024, "dtype": "float32"}


def test_fp16_hidden_states_are_normalized_in_float32(monkeypatch):
    """An fp16 model (as off-CPU) still gives exact float32 unit vectors; the injected fp32,
    training-mode head is cast to the model dtype and put in eval mode."""
    model = tiny_model().half()
    head = constant_head(bias=0.0, weight_index=2)  # sparse weight = relu(h[..., 2])
    hidden = (torch.randn(2, 5, HIDDEN, generator=torch.Generator().manual_seed(1)) * 4).half()

    def fake_forward(input_ids, attention_mask, **_):
        return SimpleNamespace(last_hidden_state=hidden)

    monkeypatch.setattr(model, "forward", fake_forward)
    ids = [[10, 11, 12], [20, 21, 22]]  # <s> + 3 ids + </s> = the 5 hidden positions
    out = make_embedder(head, model=model).encode_passages([" ".join(map(str, r)) for r in ids])
    expected = torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1).numpy()
    assert out.dense.dtype == np.float32
    np.testing.assert_allclose(out.dense, expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(out.dense.astype(np.float64), axis=1), 1.0,
                               atol=1e-6)  # normalizing in fp16 is ~3e-4 off
    assert head.weight.dtype == torch.float16 and not head.training
    weights = torch.relu(hidden[:, 1:4, 2]).float().numpy()
    for vec, row_ids, row_weights in zip(out.sparse, ids, weights, strict=True):
        keep = row_weights > 0
        assert vec.indices == [i for i, k in zip(row_ids, keep, strict=True) if k]
        assert vec.values == row_weights[keep].tolist()


def test_dense_is_unit_norm_float32_and_exposes_dim():
    embedder = make_embedder()
    out = embedder.encode_passages(["10 11 12", "13 14", "15 16 17 18 19"])
    assert isinstance(out, EmbeddingOutput)
    assert embedder.dim == HIDDEN and embedder.model_name == "tiny/xlmr"
    assert out.dense.dtype == np.float32 and out.dense.shape == (3, HIDDEN)
    np.testing.assert_allclose(np.linalg.norm(out.dense, axis=1), 1.0, atol=1e-5)
    assert len(out.sparse) == 3


def test_special_and_padding_ids_never_in_sparse_output():
    embedder = make_embedder(constant_head(bias=1.0))  # every position gets weight 1.0
    texts = ["0 1 2 3 50 60", "hello 70", "80 81 82 83 84 85 86 87 88"]  # "hello" -> <unk>
    out = embedder.encode_passages(texts)
    assert [v.indices for v in out.sparse] == [[50, 60], [70], list(range(80, 89))]
    for vec in out.sparse:
        assert not {CLS, PAD, EOS, UNK} & set(vec.indices)
        assert all(w == 1.0 and type(w) is float for w in vec.values)
        assert all(type(i) is int for i in vec.indices)


def test_repeated_tokens_keep_max_weight_and_drop_non_positive(monkeypatch):
    model = tiny_model()
    embedder = make_embedder(constant_head(bias=0.0, weight_index=0), model=model)
    per_position = [5.0, 0.2, 0.5, 0.9, -1.0, 0.4, 3.0]  # <s> 7 8 7 9 7 </s>

    def fake_forward(input_ids, attention_mask, **_):
        hidden = torch.zeros(*input_ids.shape, HIDDEN)
        hidden[0, :, 0] = torch.tensor(per_position)
        hidden[:, 0, 1] = 1.0
        return SimpleNamespace(last_hidden_state=hidden)

    monkeypatch.setattr(model, "forward", fake_forward)  # sparse weight = relu(h[..., 0])
    (vec,) = embedder.encode_passages(["7 8 7 9 7"]).sparse
    assert vec.indices == [7, 8]  # 9 has relu weight 0; cls/eos excluded despite high weight
    assert vec.values == pytest.approx([0.9, 0.5])  # max, not the sum 1.5


def test_batches_sorted_by_length_and_input_order_restored():
    texts = ["20 21", "30 31 32 33 34 35", "40", "50 51 52 53"]
    tokenizer = FakeTokenizer()
    out = make_embedder(tokenizer=tokenizer, batch_size=2).encode_passages(texts)
    assert [c["texts"] for c in tokenizer.calls] == [[texts[1], texts[3]], [texts[0], texts[2]]]
    expected_ids = [[20, 21], [30, 31, 32, 33, 34, 35], [40], [50, 51, 52, 53]]
    assert [v.indices for v in out.sparse] == expected_ids
    single = make_embedder(batch_size=1)
    for i, text in enumerate(texts):
        alone = single.encode_passages([text])
        np.testing.assert_allclose(out.dense[i], alone.dense[0], atol=1e-5)
    assert not np.allclose(out.dense[0], out.dense[1], atol=1e-3)


def test_query_and_passage_max_length():
    tokenizer = FakeTokenizer()
    embedder = make_embedder(tokenizer=tokenizer, max_length_passage=64, max_length_query=8)
    text = " ".join(str(i) for i in range(100, 130))
    passage = embedder.encode_passages([text])
    query = embedder.encode_queries([text])
    assert [c["max_length"] for c in tokenizer.calls] == [64, 8]
    assert query.sparse[0].indices == list(range(100, 106))  # 8 - <s> - </s>
    assert passage.sparse[0].indices == list(range(100, 130))
    # no instruction prefix: the query text reaches the tokenizer unchanged
    assert tokenizer.calls[1]["texts"] == [text]


def test_empty_input_does_not_run_the_model():
    tokenizer = FakeTokenizer()
    embedder = make_embedder(tokenizer=tokenizer)
    for out in (embedder.encode_passages([]), embedder.encode_queries([])):
        assert out.dense.shape == (0, HIDDEN) and out.dense.dtype == np.float32
        assert out.sparse == []
    assert tokenizer.calls == []
    with pytest.raises(TypeError):
        embedder.encode_queries("a single string")


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=needs_mps)])
def test_lazy_load_wires_dtype_device_sparse_head_and_env(monkeypatch, tmp_path, device):
    model = tiny_model()
    head_path = tmp_path / "sparse_linear.pt"
    torch.save(constant_head(bias=2.0).state_dict(), head_path)  # fp32 on disk, like the hub
    loaded = install_loader_stubs(monkeypatch, model, FakeTokenizer(), head_path)
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    dtype = torch.float32 if device == "cpu" else torch.float16

    embedder = BGEM3Embedder("org/model", device=device, use_fp16=True)
    assert loaded == {}  # nothing loads at construction
    texts = ["5 6", "7 8 9 10"]
    out = embedder.encode_queries(texts)
    assert loaded == {"model": ("org/model", {"dtype": dtype}),
                      "tokenizer": "org/model", "download": ("org/model", "sparse_linear.pt")}
    assert os.environ["DISABLE_SAFETENSORS_CONVERSION"] == "1"
    head = embedder._sparse_linear
    assert (head.weight.dtype, head.weight.device.type) == (dtype, device)
    assert next(model.parameters()).device.type == device
    assert not model.training and not head.training
    assert out.sparse == [SparseVector([5, 6], [2.0, 2.0]), SparseVector([7, 8, 9, 10], [2.0] * 4)]
    assert out.dense.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(out.dense.astype(np.float64), axis=1), 1.0,
                               atol=1e-6)
    reference = make_embedder().encode_queries(texts)  # same tiny weights, fp32 on CPU
    np.testing.assert_allclose(out.dense, reference.dense, atol=1e-2)


def test_local_model_directory_reads_sparse_head_from_disk(monkeypatch, tmp_path):
    model_dir = tmp_path / "bge-m3"
    model_dir.mkdir()
    torch.save(constant_head(bias=3.0).state_dict(), model_dir / "sparse_linear.pt")
    loaded = install_loader_stubs(monkeypatch, tiny_model(), FakeTokenizer())
    out = BGEM3Embedder(str(model_dir), device="cpu").encode_queries(["5 6"])
    assert out.sparse[0] == SparseVector([5, 6], [3.0, 3.0])
    assert loaded == {"model": (str(model_dir), {"dtype": torch.float32}),
                      "tokenizer": str(model_dir)}


@pytest.mark.slow
def test_real_bge_m3_reproduces_model_card():
    from src.config import load_config

    cfg = load_config()["embedding"]
    embedder = BGEM3Embedder(cfg["model"], device=cfg["device"], use_fp16=cfg["use_fp16"],
                             batch_size=cfg["batch_size"],
                             max_length_passage=cfg["max_length_passage"],
                             max_length_query=cfg["max_length_query"])
    queries = ["What is BGE M3?", "Defination of BM25"]
    passages = ["BGE M3 is an embedding model supporting dense retrieval, lexical matching and "
                "multi-vector interaction.",
                "BM25 is a bag-of-words retrieval function that ranks a set of documents based "
                "on the query terms appearing in each document"]
    q, p = embedder.encode_queries(queries), embedder.encode_passages(passages)
    assert q.dense.shape == (2, 1024) and q.dense.dtype == np.float32
    np.testing.assert_allclose(q.dense @ p.dense.T, [[0.626, 0.3477], [0.3496, 0.678]],
                               atol=0.01)
    lexical = [[lexical_score(a, b) for b in p.sparse] for a in q.sparse]
    np.testing.assert_allclose(lexical, [[0.1955, 0.0088], [0.0, 0.1804]], atol=0.01)


# --------------------------------------------------------------------------- embedding_cache

MODEL = "BAAI/bge-m3"


def make_entries(n: int, dim: int = 8, seed: int = 0, prefix: str = "text"):
    rng = np.random.default_rng(seed)
    entries = {}
    for i in range(n):
        dense = rng.standard_normal(dim).astype(np.float32)
        weights = rng.random(3).astype(np.float32)
        sparse = SparseVector([i, i + 100, i + 2000], [float(w) for w in weights])
        entries[cache_key(MODEL, f"{prefix} {seed} {i}")] = (dense, sparse)
    return entries


def assert_entries_equal(actual, expected):
    assert set(actual) == set(expected)
    for key, (dense, sparse) in expected.items():
        got_dense, got_sparse = actual[key]
        assert got_dense.dtype == np.float32 and got_dense.shape == dense.shape
        np.testing.assert_array_equal(got_dense, dense)
        assert got_sparse == sparse  # exact python float round-trip


def shard_paths(cache: EmbeddingCache, shard_id: int):
    stem = cache.directory / f"shard_{shard_id:06d}"
    return stem.with_suffix(".npy"), stem.with_suffix(".jsonl")


def cut_npy_to_header(path) -> None:
    """Keep only the .npy header (zero complete rows), as an interrupted copy leaves it."""
    data_bytes = np.load(path).nbytes
    path.write_bytes(path.read_bytes()[:-data_bytes])


def test_cache_key_is_deterministic_sha256(tmp_path):
    expected = hashlib.sha256(f"{MODEL}\nSection 1. Term".encode()).hexdigest()
    cache_a = EmbeddingCache(tmp_path, MODEL, "clause")
    assert cache_key(MODEL, "Section 1. Term") == expected
    assert cache_a.key("Section 1. Term") == expected
    assert cache_key("other/model", "Section 1. Term") != expected
    assert cache_key(MODEL, "Section 1. Term ") != expected
    assert slugify(MODEL) == "BAAI_bge-m3"
    with pytest.raises(ValueError):
        slugify("..")


def test_cache_roundtrip_layout_and_misses(tmp_path):
    cache = EmbeddingCache(tmp_path, MODEL, "clause")
    assert len(cache) == 0 and cache.get_many(["missing"]) == {}
    entries = make_entries(5)
    cache.put_many(entries)
    keys = list(entries)
    assert len(cache) == 5 and keys[0] in cache and "missing" not in cache
    got = cache.get_many([keys[3], "missing", keys[0]])
    assert_entries_equal(got, {k: entries[k] for k in (keys[3], keys[0])})
    directory = tmp_path / "BAAI_bge-m3" / "clause"
    assert sorted(p.name for p in directory.iterdir()) == [
        "index.json", "shard_000000.jsonl", "shard_000000.npy"]  # no temp files left behind
    index = json.loads((directory / "index.json").read_text())
    assert (index["model_name"], index["strategy"], index["dim"]) == (MODEL, "clause", 8)


def test_cache_resumes_after_reinstantiation_and_skips_existing(tmp_path):
    first = make_entries(4, seed=1)
    EmbeddingCache(tmp_path, MODEL, "shard_test", shard_size=3).put_many(first)

    reopened = EmbeddingCache(tmp_path, MODEL, "shard_test", shard_size=3)
    assert len(reopened) == 4
    assert_entries_equal(reopened.get_many(list(first)), first)
    directory = reopened.directory
    shard_files = sorted(p.name for p in directory.glob("shard_*"))
    assert len(shard_files) == 4  # 4 entries at shard_size 3 -> 2 shards

    reopened.put_many(first)  # everything already cached: nothing written
    assert sorted(p.name for p in directory.glob("shard_*")) == shard_files

    second = make_entries(2, seed=2)
    reopened.put_many({**first, **second})
    final = EmbeddingCache(tmp_path, MODEL, "shard_test")
    assert len(final) == 6
    assert_entries_equal(final.get_many([*first, *second]), {**first, **second})
    assert EmbeddingCache(tmp_path, MODEL, "clause").get_many(list(first)) == {}


def test_cache_tolerates_truncated_last_shard(tmp_path):
    first, second = make_entries(3, seed=3), make_entries(4, seed=4)
    cache = EmbeddingCache(tmp_path, MODEL, "clause")
    cache.put_many(first)
    cache.put_many(second)
    npy_path = cache.directory / "shard_000001.npy"
    jsonl_path = cache.directory / "shard_000001.jsonl"
    row_bytes = 8 * 4
    npy_path.write_bytes(npy_path.read_bytes()[:-(row_bytes + row_bytes // 2)])  # 2.5 rows left
    jsonl_path.write_bytes(jsonl_path.read_bytes()[:-10])  # last line cut mid-record

    reopened = EmbeddingCache(tmp_path, MODEL, "clause")
    second_keys = list(second)
    assert len(reopened) == 3 + 2
    got = reopened.get_many([*first, *second_keys])
    assert_entries_equal(got, {**first, **{k: second[k] for k in second_keys[:2]}})

    reopened.put_many(second)  # only the two lost entries are re-written
    healed = EmbeddingCache(tmp_path, MODEL, "clause")
    assert len(healed) == 7
    assert_entries_equal(healed.get_many([*first, *second]), {**first, **second})


def test_cache_ignores_shards_not_committed_to_index(tmp_path):
    first, second = make_entries(2, seed=5), make_entries(2, seed=6)
    cache = EmbeddingCache(tmp_path, MODEL, "clause")
    cache.put_many(first)
    index_path = cache.directory / "index.json"
    committed = index_path.read_bytes()
    cache.put_many(second)
    index_path.write_bytes(committed)  # simulate a crash before the index rename

    reopened = EmbeddingCache(tmp_path, MODEL, "clause")
    assert len(reopened) == 2 and reopened.get_many(list(second)) == {}
    orphan = [path.read_bytes() for path in shard_paths(reopened, 1)]
    reopened.put_many(second)  # the orphaned shard's id is not reused
    assert [path.read_bytes() for path in shard_paths(reopened, 1)] == orphan
    assert all(path.exists() for path in shard_paths(reopened, 2))
    assert_entries_equal(EmbeddingCache(tmp_path, MODEL, "clause").get_many([*first, *second]),
                         {**first, **second})


@pytest.mark.parametrize("dropped", [1, 2])  # a middle shard, the last shard
def test_cache_never_reuses_the_id_of_a_dropped_shard(tmp_path, dropped):
    batches = [make_entries(2, seed=seed) for seed in (10, 11, 12)]
    cache = EmbeddingCache(tmp_path, MODEL, "clause")
    for batch in batches:
        cache.put_many(batch)
    lost_npy = shard_paths(cache, dropped)[0]
    cut_npy_to_header(lost_npy)
    lost_bytes = lost_npy.read_bytes()
    kept = {key: entry for i, batch in enumerate(batches) if i != dropped
            for key, entry in batch.items()}

    reopened = EmbeddingCache(tmp_path, MODEL, "clause")
    assert len(reopened) == 4  # the shard with no complete row is dropped
    new = make_entries(2, seed=13)
    reopened.put_many(new)
    assert all(path.exists() for path in shard_paths(reopened, 3))
    assert lost_npy.read_bytes() == lost_bytes  # the dropped shard's files are not overwritten

    final = EmbeddingCache(tmp_path, MODEL, "clause")
    assert_entries_equal(final.get_many([*kept, *new, *batches[dropped]]), {**kept, **new})
    final.put_many(batches[dropped])
    everything = {**kept, **new, **batches[dropped]}
    assert_entries_equal(EmbeddingCache(tmp_path, MODEL, "clause").get_many(list(everything)),
                         everything)


def test_cache_interrupted_put_changes_nothing_visible(tmp_path, monkeypatch):
    first, second = make_entries(2, seed=20), make_entries(2, seed=21)
    cache = EmbeddingCache(tmp_path, MODEL, "clause", shard_size=2)
    cache.put_many(first)
    cache.put_many(second)
    cut_npy_to_header(shard_paths(cache, 1)[0])
    reopened = EmbeddingCache(tmp_path, MODEL, "clause", shard_size=2)

    real_write, jsonl_writes = embedding_cache._atomic_write, []

    def crash_on_second_jsonl(path, data):
        if path.suffix == ".jsonl":
            jsonl_writes.append(path.name)
            if len(jsonl_writes) == 2:
                raise KeyboardInterrupt
        return real_write(path, data)

    new = make_entries(4, seed=22)  # two shards: the first is fully written, then the crash
    monkeypatch.setattr(embedding_cache, "_atomic_write", crash_on_second_jsonl)
    with pytest.raises(KeyboardInterrupt):
        reopened.put_many(new)
    monkeypatch.undo()
    assert jsonl_writes == ["shard_000002.jsonl", "shard_000003.jsonl"]
    assert len(reopened) == 2 and not any(key in reopened for key in new)

    after = EmbeddingCache(tmp_path, MODEL, "clause")
    assert_entries_equal(after.get_many([*first, *second, *new]), first)


@pytest.mark.parametrize("corruption", ["jsonl_key", "jsonl_not_utf8", "npy_row"])
def test_cache_forgets_entries_that_fail_verification_and_put_repairs_them(tmp_path,
                                                                           corruption):
    entries = make_entries(3, seed=30)
    keys = list(entries)
    cache = EmbeddingCache(tmp_path, MODEL, "clause")
    cache.put_many(entries)
    npy_path, jsonl_path = shard_paths(cache, 0)
    if corruption.startswith("jsonl"):  # same size: one byte of the first key changes
        raw = bytearray(jsonl_path.read_bytes())
        pos = raw.index(b'"key":"') + len(b'"key":"')
        if corruption == "jsonl_not_utf8":
            raw[pos] = 0xFF
        else:
            raw[pos] = ord("0") if raw[pos] != ord("0") else ord("1")
        jsonl_path.write_bytes(bytes(raw))
    else:  # same size: the first dense row changes
        raw = bytearray(npy_path.read_bytes())
        start = len(raw) - np.load(npy_path).nbytes
        raw[start:start + 4] = np.float32(123.0).tobytes()
        npy_path.write_bytes(bytes(raw))

    reopened = EmbeddingCache(tmp_path, MODEL, "clause")
    assert keys[0] in reopened  # file sizes are unchanged, so the load-time check passes
    assert_entries_equal(reopened.get_many(keys), {key: entries[key] for key in keys[1:]})
    assert keys[0] not in reopened and len(reopened) == 2
    reopened.put_many(entries)  # only the forgotten entry is stored again
    assert sorted(p.name for p in reopened.directory.glob("shard_*")) == [
        "shard_000000.jsonl", "shard_000000.npy", "shard_000001.jsonl", "shard_000001.npy"]
    healed = EmbeddingCache(tmp_path, MODEL, "clause")
    assert len(healed) == 3
    assert_entries_equal(healed.get_many(keys), entries)


@pytest.mark.parametrize("sizes", [(2, 2), (2, 3)])  # same-size files pass the load check
def test_cache_never_returns_vectors_from_another_shards_files(tmp_path, sizes):
    first, second = make_entries(sizes[0], seed=40), make_entries(sizes[1], seed=41)
    cache = EmbeddingCache(tmp_path, MODEL, "clause")
    cache.put_many(first)
    cache.put_many(second)
    for path_0, path_1 in zip(shard_paths(cache, 0), shard_paths(cache, 1), strict=True):
        data_0 = path_0.read_bytes()  # both files of shards 0 and 1 trade places
        path_0.write_bytes(path_1.read_bytes())
        path_1.write_bytes(data_0)

    reopened = EmbeddingCache(tmp_path, MODEL, "clause")
    if sizes[0] != sizes[1]:
        assert len(reopened) == 0  # every changed-size shard is salvaged to its verified rows
    assert reopened.get_many([*first, *second]) == {}
    assert len(reopened) == 0
    reopened.put_many({**first, **second})
    assert_entries_equal(EmbeddingCache(tmp_path, MODEL, "clause").get_many([*first, *second]),
                         {**first, **second})


def test_cache_fingerprint_must_match(tmp_path):
    fingerprint = make_embedder().fingerprint
    assert fingerprint == {"max_length_passage": 64, "dtype": "float32"}
    EmbeddingCache(tmp_path, MODEL, "clause", fingerprint=fingerprint).put_many(make_entries(1))
    assert len(EmbeddingCache(tmp_path, MODEL, "clause", fingerprint=dict(fingerprint))) == 1
    for other in ({**fingerprint, "max_length_passage": 1024}, {**fingerprint, "dtype": "float16"},
                  None):
        with pytest.raises(ValueError, match="fingerprint"):
            EmbeddingCache(tmp_path, MODEL, "clause", fingerprint=other)
    index = json.loads((tmp_path / "BAAI_bge-m3" / "clause" / "index.json").read_text())
    assert index["fingerprint"] == fingerprint
    with pytest.raises(TypeError):
        EmbeddingCache(tmp_path, MODEL, "shard_test", fingerprint={"dtype": torch.float16})


def test_cache_rejects_bad_entries_and_foreign_directories(tmp_path):
    fresh = EmbeddingCache(tmp_path / "fresh", MODEL, "clause")
    with pytest.raises(ValueError):
        fresh.put_many({"k": (np.zeros(0, dtype=np.float32), SparseVector())})
    with pytest.raises(TypeError):  # validated before anything is written
        fresh.put_many({**make_entries(2), "bad": (np.zeros(8, dtype=np.float32),
                                                   {"indices": [1], "values": [1.0]})})
    assert len(fresh) == 0 and not fresh.directory.exists()

    cache = EmbeddingCache(tmp_path, MODEL, "clause")
    cache.put_many(make_entries(1, dim=8))
    with pytest.raises(ValueError):
        cache.put_many({"k": (np.zeros(4, dtype=np.float32), SparseVector())})
    with pytest.raises(ValueError):
        cache.put_many({"k2": (np.zeros((2, 8), dtype=np.float32), SparseVector())})
    assert len(cache) == 1
    # "BAAI_bge-m3" maps to the same directory as "BAAI/bge-m3" but is a different model
    with pytest.raises(ValueError):
        EmbeddingCache(tmp_path, "BAAI_bge-m3", "clause")

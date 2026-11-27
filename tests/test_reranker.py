"""CrossEncoderReranker with a fake tokenizer/model (fast) and the real model (slow)."""
from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace

import pytest
import torch

from src.data.schemas import RetrievedChunk
from src.retrieval.reranker import (
    CACHE_FILENAME,
    CrossEncoderReranker,
    RerankCache,
    rerank_cache_key,
)
from src.vectorstore.indexer import embedded_text

CLS, PAD, SEP = 0, 1, 2
_WORD_RE = re.compile(r"\S+")


def _word_id(word: str) -> int:
    normalized = word.lower().strip(".,;:?!'\"")
    return 10 + int(hashlib.sha1(normalized.encode()).hexdigest()[:6], 16) % 50_000


class FakeTokenizer:
    """Whitespace tokenizer with the HF call conventions the reranker relies on.

    Like HF with ``truncation="only_second"``, a pair whose first sequence (the query) leaves
    no room for the passage raises instead of being silently truncated.
    """

    def __init__(self) -> None:
        self.pair_calls: list[tuple[list[str], list[str], int]] = []

    def __call__(self, text, text_pair=None, *, add_special_tokens=True, truncation=False,
                 max_length=None, return_offsets_mapping=False, padding=False,
                 return_tensors=None):
        if text_pair is None:  # single text (query cap)
            assert add_special_tokens is False and return_offsets_mapping is True
            spans = [m.span() for m in _WORD_RE.finditer(text)]
            if truncation:
                spans = spans[:max_length]
            return {"input_ids": [_word_id(text[s:e]) for s, e in spans],
                    "offset_mapping": spans}
        assert truncation == "only_second" and padding is True and return_tensors == "pt"
        self.pair_calls.append((list(text), list(text_pair), max_length))
        rows = []
        for query, passage in zip(text, text_pair, strict=True):
            q_ids = [_word_id(w) for w in query.split()]
            room = max_length - len(q_ids) - 4
            if room < 0:
                raise ValueError("Truncation error: Sequence to truncate too short to respect "
                                 "the provided max_length")
            p_ids = [_word_id(w) for w in passage.split()][:room]
            rows.append([CLS, *q_ids, SEP, SEP, *p_ids, SEP])
        width = max(len(row) for row in rows)
        ids = torch.tensor([row + [PAD] * (width - len(row)) for row in rows])
        return {"input_ids": ids, "attention_mask": (ids != PAD).long()}


class FakeModel:
    """Logit = distinct query words found in the passage - 0.001 * passage length."""

    def __init__(self, value: float | None = None) -> None:
        self.batches: list[tuple[int, int]] = []
        self.value = value

    def __call__(self, input_ids, attention_mask):
        self.batches.append(tuple(input_ids.shape))
        logits = []
        for row, mask in zip(input_ids.tolist(), attention_mask.tolist(), strict=True):
            tokens = [t for t, m in zip(row, mask, strict=True) if m]
            sep = tokens.index(SEP)
            query, passage = set(tokens[1:sep]), tokens[sep + 2:-1]
            logits.append(len(query & set(passage)) - 0.001 * len(passage))
        if self.value is not None:
            logits = [self.value] * len(logits)
        return SimpleNamespace(logits=torch.tensor(logits, dtype=torch.float16).view(-1, 1))


def make_reranker(**kwargs) -> CrossEncoderReranker:
    kwargs.setdefault("model", FakeModel())
    kwargs.setdefault("tokenizer", FakeTokenizer())
    return CrossEncoderReranker("fake/reranker", device="cpu", **kwargs)


def _chunk(cid: str, text: str, **fields) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, document_id="doc", text=text, start_char=0,
                          end_char=len(text), **fields)


QUERY = "Which state law governs this agreement?"
TEXTS = [
    "Payment is due within thirty days of invoice.",
    "This agreement is governed by the law of the State of Delaware.",
    "The supplier shall deliver the goods.",
    "Which law governs? The state law of New York governs this agreement exclusively.",
]


def test_score_is_deterministic_and_in_input_order():
    reranker = make_reranker(batch_size=2)
    scores = reranker.score(QUERY, TEXTS)
    assert scores == reranker.score(QUERY, TEXTS)
    assert scores == [reranker.score(QUERY, [text])[0] for text in TEXTS]
    assert scores.index(max(scores)) == 3 and scores[1] > scores[0]
    assert all(isinstance(s, float) for s in scores)


def test_pairs_sorted_by_length_then_batched():
    tokenizer, model = FakeTokenizer(), FakeModel()
    reranker = make_reranker(batch_size=2, tokenizer=tokenizer, model=model)
    texts = ["aa " * n for n in (3, 9, 1, 7, 5)]
    reranker.score(QUERY, texts)
    assert [shape[0] for shape in model.batches] == [2, 2, 1]
    passages = [p for _, batch, _ in tokenizer.pair_calls for p in batch]
    assert passages == sorted(texts, key=len, reverse=True)
    assert all(max_length == 1024 for _, _, max_length in tokenizer.pair_calls)


def test_query_cap_applied_before_pairing():
    tokenizer, model = FakeTokenizer(), FakeModel()
    reranker = make_reranker(max_length=40, query_max_fraction=0.5, tokenizer=tokenizer,
                             model=model)
    assert reranker.query_max_tokens == 20
    long_query = "  ".join(f"w{i}" for i in range(60)) + " ?"
    with pytest.raises(ValueError, match="Truncation error"):  # uncapped, the pair is invalid
        tokenizer([long_query], ["w2 w3"], padding=True, truncation="only_second",
                  max_length=40, return_tensors="pt")
    tokenizer.pair_calls.clear()
    reranker.score(long_query, ["w1 " * 60, "w2 w3"])
    queries = {q for qs, _, _ in tokenizer.pair_calls for q in qs}
    assert queries == {"  ".join(f"w{i}" for i in range(20))}
    assert reranker.cap_query(QUERY) == QUERY
    assert make_reranker().query_max_tokens == 768  # 0.75 * 1024


def test_real_tokenizer_query_cap_and_pair_width():
    """Tokenizer-only check (no weights) of the real offset/truncation semantics."""
    transformers = pytest.importorskip("transformers")
    from src.config import load_config

    name = load_config()["reranker"]["model"]
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(name, local_files_only=True)
    except OSError:
        pytest.skip(f"{name} tokenizer is not in the local HF cache")
    model = FakeModel(value=0.0)
    reranker = CrossEncoderReranker(name, device="cpu", tokenizer=tokenizer, model=model)
    for unit in ("clause ", "\u5408\u540c\u6761\u6b3e", "12345 ", "\U0001f4c4 "):
        query = unit * 1000  # > 768 tokens for every script
        capped = reranker.cap_query(query)
        assert query.startswith(capped)
        assert len(tokenizer(capped, add_special_tokens=False)["input_ids"]) == 768
        model.batches.clear()
        assert reranker.score(query, ["passage text " * 600, "short passage"]) == [0.0, 0.0]
        assert model.batches == [(2, 1024)]


def test_contract_named_in_query_reorders_identical_clauses():
    law = "This Agreement shall be governed by the laws of the State of Delaware."
    acme = _chunk("acme_c1", law, display_name="ACME Supply Agreement",
                  section_title="Governing Law", rrf_rank=1)
    globex = acme.model_copy(update={"chunk_id": "globex_c1", "document_id": "globex",
                                     "display_name": "GLOBEX License Agreement", "rrf_rank": 2})
    query = "Which law governs this agreement? (Contract: GLOBEX License Agreement)"

    tokenizer = FakeTokenizer()
    reranker = make_reranker(tokenizer=tokenizer)
    assert reranker.contextual_header is True
    ranked = reranker.rerank(query, [acme, globex], top_k=2)
    assert [c.chunk_id for c in ranked] == ["globex_c1", "acme_c1"]
    assert ranked[0].rerank_score > ranked[1].rerank_score
    scored = [p for _, batch, _ in tokenizer.pair_calls for p in batch]
    assert sorted(scored) == sorted(embedded_text(c, True) for c in (acme, globex))
    assert reranker.passage_text(globex) == (
        f"Contract: GLOBEX License Agreement\nSection: Governing Law\n\n{law}")

    plain = make_reranker(contextual_header=False).rerank(query, [acme, globex], top_k=1)
    assert [c.chunk_id for c in plain] == ["acme_c1"]  # text-only scores tie: input order


def test_rerank_sets_fields_stable_and_copies():
    reranker = make_reranker()
    chunks = [_chunk("a", TEXTS[0], rrf_rank=1), _chunk("b", TEXTS[1], rrf_rank=2),
              _chunk("c", TEXTS[1], rrf_rank=3), _chunk("d", TEXTS[3], rrf_rank=4)]
    ranked = reranker.rerank(QUERY, chunks, top_k=3)
    assert [c.chunk_id for c in ranked] == ["d", "b", "c"]  # b/c tie keeps input order
    assert [c.rerank_rank for c in ranked] == [1, 2, 3]
    assert ranked[1].rerank_score == ranked[2].rerank_score
    assert [c.rrf_rank for c in ranked] == [4, 2, 3]
    assert all(c.rerank_score is None for c in chunks)
    assert len(reranker.rerank(QUERY, chunks, top_k=10)) == 4
    assert reranker.rerank(QUERY, chunks, top_k=0) == []


def test_cache_hits_avoid_model_calls(tmp_path):
    chunks = [_chunk(f"c{i}", text) for i, text in enumerate(TEXTS)]
    first_cache = RerankCache(tmp_path)
    first_model = FakeModel()
    first = make_reranker(model=first_model, cache=first_cache).rerank(QUERY, chunks, top_k=4)
    assert first_model.batches and first_cache.stats() == {"hits": 0, "misses": 4, "size": 4}
    assert (tmp_path / CACHE_FILENAME).exists()

    cache = RerankCache(tmp_path)  # reloaded from disk
    tokenizer, model = FakeTokenizer(), FakeModel()
    reranker = make_reranker(model=model, tokenizer=tokenizer, cache=cache)
    second = reranker.rerank(QUERY, chunks, top_k=4)
    assert model.batches == [] and tokenizer.pair_calls == []
    assert cache.stats() == {"hits": 4, "misses": 0, "size": 4}
    assert [(c.chunk_id, c.rerank_score) for c in second] == [
        (c.chunk_id, c.rerank_score) for c in first]

    edited = [*chunks[:3], _chunk("c3", "An edited passage about state law.")]
    reranker.rerank(QUERY, edited, top_k=4)
    assert [batch for _, batch, _ in tokenizer.pair_calls] == [
        [reranker.passage_text(edited[3])]]
    assert cache.stats()["hits"] == 7 and cache.stats()["misses"] == 1

    other_settings = make_reranker(max_length=512, cache=cache, model=FakeModel())
    other_settings.rerank(QUERY, chunks[:1], top_k=1)
    assert other_settings.cache_model_id != reranker.cache_model_id
    assert cache.stats()["misses"] == 2

    no_header = make_reranker(contextual_header=False, cache=cache, model=FakeModel())
    assert no_header.cache_model_id == reranker.cache_model_id  # passage text is in the key
    no_header.rerank(QUERY, chunks[:1], top_k=1)
    assert cache.stats()["misses"] == 3

    # fp16 and fp32 logits differ, as can device kernels: never share cached scores
    ids = {CrossEncoderReranker("m", device=device, use_fp16=fp16).cache_model_id
           for device, fp16 in (("cpu", True), ("mps", True), ("mps", False))}
    assert len(ids) == 3
    assert "dtype=float16,device=mps" in CrossEncoderReranker("m", device="mps").cache_model_id
    assert (CrossEncoderReranker("m", device="cpu", use_fp16=True).cache_model_id
            == CrossEncoderReranker("m", device="cpu", use_fp16=False).cache_model_id)


def test_rerank_cache_file(tmp_path):
    key = rerank_cache_key("m", "q", "chunk", "text")
    assert key != rerank_cache_key("m", "q", "chunk", "text2")
    assert key != rerank_cache_key("m", "q2", "chunk", "text")
    cache = RerankCache(tmp_path / "nested")
    assert cache.get(key) is None
    cache.put(key, 1.25)
    assert cache.get(key) == 1.25
    with open(tmp_path / "nested" / CACHE_FILENAME, "a", encoding="utf-8") as f:
        f.write('{"key": "torn", "sco')  # interrupted write: no trailing newline
    reloaded = RerankCache(tmp_path / "nested")
    assert reloaded.get(key) == 1.25 and reloaded.get("torn") is None
    assert reloaded.stats() == {"hits": 1, "misses": 1, "size": 1}

    reloaded.put_many({"k2": 2.0, "k3": 3.0})  # appended after the torn line
    again = RerankCache(tmp_path / "nested")
    assert [again.get(k) for k in (key, "torn", "k2", "k3")] == [1.25, None, 2.0, 3.0]
    again.put("k4", 4.0)  # a file that already ends with a newline gets no blank line
    lines = (tmp_path / "nested" / CACHE_FILENAME).read_text(encoding="utf-8").split("\n")
    assert "" not in lines[:-1] and lines[-1] == ""
    assert RerankCache(tmp_path / "nested").stats()["size"] == 4


def test_empty_inputs_never_load_the_model():
    reranker = CrossEncoderReranker("not-a-real/model", device="cpu")
    assert reranker.score(QUERY, []) == []
    assert reranker.rerank(QUERY, [], top_k=5) == []
    assert reranker._model is None and reranker._tokenizer is None


def test_non_finite_scores_raise():
    reranker = make_reranker(model=FakeModel(value=float("nan")))
    with pytest.raises(RuntimeError, match="non-finite"):
        reranker.score(QUERY, TEXTS)


def test_device_and_dtype():
    assert make_reranker().dtype == torch.float32  # fp16 only off-CPU
    assert CrossEncoderReranker("m", device="mps").dtype == torch.float16
    assert CrossEncoderReranker("m", device="mps", use_fp16=False).dtype == torch.float32
    assert CrossEncoderReranker("m", device="auto").device in {"mps", "cuda", "cpu"}


@pytest.mark.parametrize("kwargs", [{"batch_size": 0}, {"query_max_fraction": 0.0},
                                    {"query_max_fraction": 1.0}])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        make_reranker(**kwargs)
    with pytest.raises(ValueError, match="top_k"):
        make_reranker().rerank(QUERY, [_chunk("a", "x")], top_k=-1)


@pytest.mark.slow
def test_real_reranker_ranks_on_topic_passage_first_and_is_deterministic():
    from src.config import load_config

    cfg = load_config()["reranker"]
    reranker = CrossEncoderReranker(cfg["model"], device=cfg["device"],
                                    max_length=cfg["max_length"], batch_size=cfg["batch_size"],
                                    use_fp16=cfg["use_fp16"],
                                    query_max_fraction=cfg["query_max_fraction"])
    query = "Which state's law governs this agreement?"
    off_topic = ("The Distributor shall maintain adequate inventory of the Products and submit "
                 "monthly sales reports to the Company.")
    on_topic = ("This Agreement shall be governed by and construed in accordance with the laws "
                "of the State of New York, without regard to its conflict of laws principles.")
    first = reranker.score(query, [off_topic, on_topic])
    second = reranker.score(query, [off_topic, on_topic])
    assert first[1] > first[0]
    assert first == pytest.approx(second, abs=1e-5)
    ranked = reranker.rerank(query, [_chunk("off", off_topic), _chunk("on", on_topic)], top_k=2)
    assert [c.chunk_id for c in ranked] == ["on", "off"]

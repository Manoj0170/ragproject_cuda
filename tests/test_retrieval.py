"""Qdrant (in-memory) indexing and dense / sparse / hybrid retrieval with a fake embedder."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from src.chunking.chunk_utils import link_neighbors, make_chunk_id
from src.data.schemas import Chunk, RetrievedChunk
from src.embeddings.types import EmbeddingOutput, SparseVector
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import DEFAULT_RETRIEVAL_CFG, HybridRetriever
from src.retrieval.rrf import reciprocal_rank_fusion
from src.retrieval.sparse_retriever import SparseRetriever
from src.utils.io import read_jsonl
from src.utils.logging import QueryLogger
from src.vectorstore import qdrant_client as qdrant_factory
from src.vectorstore.collection import (
    collection_exists,
    create_collection,
    delete_collection,
    document_filter,
    search_named_vector,
)
from src.vectorstore.indexer import embedded_text, index_chunks, point_id

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

DIM = 64
COLLECTION = "test_chunks"
STOPWORDS = frozenset({"the", "of", "and", "this", "shall", "by", "be", "to", "a", "any"})
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _hash(token: str) -> int:
    return int(hashlib.sha1(token.encode("utf-8")).hexdigest()[:8], 16)


class FakeEmbedder:
    """Deterministic hashed bag-of-words: unit dense vectors + sparse token-count weights.

    Stopwords get no sparse weight, so a stopword-only text has an empty sparse vector.
    """

    model_name = "fake-bow"
    dim = DIM

    def __init__(self) -> None:
        self.passage_calls: list[list[str]] = []
        self.query_calls: list[list[str]] = []

    def encode_passages(self, texts: list[str]) -> EmbeddingOutput:
        self.passage_calls.append(list(texts))
        return self._encode(texts)

    def encode_queries(self, texts: list[str]) -> EmbeddingOutput:
        self.query_calls.append(list(texts))
        return self._encode(texts)

    @staticmethod
    def _encode(texts: list[str]) -> EmbeddingOutput:
        dense = np.zeros((len(texts), DIM), dtype=np.float32)
        sparse = []
        for row, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            weights: dict[int, float] = {}
            for token in tokens:
                h = _hash(token)
                dense[row, h % DIM] += 1.0
                if token not in STOPWORDS:
                    weights[h % 100_000] = weights.get(h % 100_000, 0.0) + 1.0
            if not tokens:
                dense[row, 0] = 1.0
            dense[row] /= np.linalg.norm(dense[row])
            sparse.append(SparseVector.from_dict(weights))
        return EmbeddingOutput(dense=dense, sparse=sparse)


class FakeCache:
    """In-memory stand-in for EmbeddingCache (same key/get_many/put_many interface)."""

    def __init__(self, model_name: str = "fake-bow") -> None:
        self.model_name = model_name
        self.store: dict[str, tuple[np.ndarray, SparseVector]] = {}
        self.put_calls = 0

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}\n{text}".encode()).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, tuple[np.ndarray, SparseVector]]:
        return {k: self.store[k] for k in keys if k in self.store}

    def put_many(self, items: dict[str, tuple[np.ndarray, SparseVector]]) -> None:
        self.put_calls += 1
        self.store.update(items)


class FakeReranker:
    """Scores candidates by query-token overlap; records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], int]] = []

    def rerank(self, query: str, chunks: list[RetrievedChunk],
               top_k: int) -> list[RetrievedChunk]:
        self.calls.append((query, [c.chunk_id for c in chunks], top_k))
        q = set(_TOKEN_RE.findall(query.lower()))
        scores = [float(len(q & set(_TOKEN_RE.findall(c.text.lower())))) for c in chunks]
        order = sorted(range(len(chunks)), key=lambda i: -scores[i])[:top_k]
        return [chunks[i].model_copy(update={"rerank_score": scores[i], "rerank_rank": r})
                for r, i in enumerate(order, start=1)]


ACME = "acme_supply_agreement_1a2b3c4d"
GLOBEX = "globex_license_agreement_5e6f7a8b"
CONTRACTS = {
    ACME: ("ACME Supply Agreement", [
        ("Preamble", "This Supply Agreement is entered into by Acme Corp and Beta LLC."),
        ("Governing Law", "This Agreement shall be governed by the laws of the State of "
                          "Delaware."),
        ("Termination", "Either party may terminate this Agreement upon ninety days written "
                        "notice."),
        ("Confidentiality", "The receiving party shall keep the Zanzibar formula strictly "
                            "confidential."),
    ]),
    GLOBEX: ("GLOBEX License Agreement", [
        ("Preamble", "This License Agreement is made between Globex Inc and Initech Ltd."),
        ("Governing Law", "This Agreement shall be governed by the laws of the State of New "
                          "York."),
        ("Termination", "Licensor may terminate this License immediately upon material "
                        "breach."),
        (None, "Licensee shall pay royalties quarterly within thirty days of invoice."),
    ]),
}


def make_chunks() -> list[Chunk]:
    chunks: list[Chunk] = []
    for document_id, (display_name, sections) in CONTRACTS.items():
        doc_chunks, offset = [], 0
        for index, (section, text) in enumerate(sections):
            doc_chunks.append(Chunk(
                chunk_id=make_chunk_id(document_id, index), document_id=document_id,
                display_name=display_name, chunk_index=index, section_title=section, text=text,
                start_char=offset, end_char=offset + len(text), token_count=len(text.split())))
            offset += len(text) + 2
        chunks.extend(link_neighbors(doc_chunks))
    return chunks


def new_client(chunks: list[Chunk] | None = None, contextual_header: bool = False,
               embedder: FakeEmbedder | None = None) -> QdrantClient:
    client = qdrant_factory.get_client(":memory:")
    create_collection(client, COLLECTION, dense_dim=DIM)
    if chunks is not None:
        index_chunks(client, COLLECTION, chunks, embedder or FakeEmbedder(), cache=None,
                     contextual_header=contextual_header, show_progress=False)
    return client


@pytest.fixture()
def chunks() -> list[Chunk]:
    return make_chunks()


@pytest.fixture()
def indexed(chunks) -> QdrantClient:
    return new_client(chunks)


def _query(text: str) -> EmbeddingOutput:
    return FakeEmbedder._encode([text])


def _ids(results: list[RetrievedChunk]) -> list[str]:
    return [c.chunk_id for c in results]


# --------------------------------------------------------------------------- #
# client, collection, indexing
# --------------------------------------------------------------------------- #

def test_get_client_modes(monkeypatch, tmp_path):
    assert isinstance(qdrant_factory.get_client(":memory:"), QdrantClient)
    local = qdrant_factory.get_client(None, path=str(tmp_path / "qdrant"))
    create_collection(local, "c", dense_dim=4)
    assert collection_exists(local, "c")
    local.close()
    prefixed = qdrant_factory.get_client(f"local:{tmp_path / 'qdrant_prefixed'}")
    create_collection(prefixed, "c", dense_dim=4)
    assert collection_exists(prefixed, "c")
    prefixed.close()

    calls: list[dict] = []
    monkeypatch.setattr(qdrant_factory, "QdrantClient", lambda **kw: calls.append(kw) or kw)
    qdrant_factory.get_client("http://qdrant:6333", api_key="  ")
    qdrant_factory.get_client("http://qdrant:6333", api_key="secret")
    assert calls == [{"url": "http://qdrant:6333", "api_key": None},
                     {"url": "http://qdrant:6333", "api_key": "secret"}]
    with pytest.raises(ValueError):
        qdrant_factory.get_client(None)


def test_point_id_is_deterministic_uuid5():
    pid = point_id("doc_chunk_0001")
    assert pid == point_id("doc_chunk_0001") != point_id("doc_chunk_0002")
    assert pid == str(uuid.uuid5(uuid.NAMESPACE_URL, "doc_chunk_0001"))
    assert pid == "bdec5fc3-e9d1-510f-811b-753716519869"


def test_create_collection_schema_and_recreate(chunks):
    client = new_client(chunks)
    params = client.get_collection(COLLECTION).config.params
    assert params.vectors["dense"].size == DIM
    assert params.vectors["dense"].distance == models.Distance.COSINE
    assert params.sparse_vectors["sparse"].modifier == models.Modifier.NONE

    create_collection(client, COLLECTION, dense_dim=DIM)  # exists, kept
    assert client.count(COLLECTION).count == len(chunks)
    with pytest.raises(ValueError, match="dense vector"):
        create_collection(client, COLLECTION, dense_dim=DIM + 1)
    with pytest.raises(ValueError, match="sparse vector"):
        create_collection(client, COLLECTION, dense_dim=DIM, sparse_name="lexical")
    create_collection(client, COLLECTION, dense_dim=DIM, recreate=True)
    assert client.count(COLLECTION).count == 0

    assert delete_collection(client, COLLECTION) is True
    assert delete_collection(client, COLLECTION) is False
    assert not collection_exists(client, COLLECTION)


def _raw_collection(modifier: models.Modifier | None) -> QdrantClient:
    """A collection created outside create_collection: no payload index."""
    client = QdrantClient(":memory:")
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=modifier)})
    return client


def test_existing_collection_with_idf_sparse_modifier_is_rejected():
    with pytest.raises(ValueError, match="modifier NONE"):
        create_collection(_raw_collection(models.Modifier.IDF), COLLECTION, dense_dim=DIM)
    create_collection(_raw_collection(None), COLLECTION, dense_dim=DIM)  # unset == NONE


def test_existing_collection_gets_missing_document_index():
    spy = MagicMock(wraps=_raw_collection(models.Modifier.NONE))
    create_collection(spy, COLLECTION, dense_dim=DIM)
    spy.create_collection.assert_not_called()
    spy.delete_collection.assert_not_called()
    spy.create_payload_index.assert_called_once_with(
        collection_name=COLLECTION, field_name="document_id",
        field_schema=models.PayloadSchemaType.KEYWORD)

    # local mode never reports payload indexes: fake a server that does
    info = spy.get_collection(COLLECTION)
    for data_type, error in ((models.PayloadSchemaType.KEYWORD, None),
                             (models.PayloadSchemaType.TEXT, "keyword")):
        index = models.PayloadIndexInfo(data_type=data_type, points=0)
        spy.get_collection = MagicMock(return_value=info.model_copy(
            update={"payload_schema": {"document_id": index}}))
        spy.create_payload_index.reset_mock()
        if error is None:
            create_collection(spy, COLLECTION, dense_dim=DIM)
        else:
            with pytest.raises(ValueError, match=error):
                create_collection(spy, COLLECTION, dense_dim=DIM)
        spy.create_payload_index.assert_not_called()


def test_payload_index_created_before_ingest(chunks):
    spy = MagicMock(wraps=QdrantClient(":memory:"))
    create_collection(spy, COLLECTION, dense_dim=DIM)
    index_chunks(spy, COLLECTION, chunks, FakeEmbedder(), cache=None, contextual_header=True,
                 show_progress=False)
    names = [call[0] for call in spy.method_calls]
    assert names.index("create_collection") < names.index("create_payload_index") \
        < names.index("upsert")
    kwargs = spy.create_payload_index.call_args.kwargs
    assert kwargs["field_name"] == "document_id"
    assert kwargs["field_schema"] == models.PayloadSchemaType.KEYWORD
    assert all(c.kwargs["wait"] is True for c in spy.upsert.call_args_list)


def test_document_filter():
    assert document_filter(None) is None
    flt = document_filter("doc")
    assert flt.must[0].key == "document_id" and flt.must[0].match.value == "doc"


def test_embedded_text_header(chunks):
    chunk = chunks[1]
    assert embedded_text(chunk, contextual_header=False) == chunk.text
    assert embedded_text(chunk, contextual_header=True) == (
        f"Contract: ACME Supply Agreement\nSection: Governing Law\n\n{chunk.text}")
    no_section = chunks[-1]
    assert embedded_text(no_section, True).startswith(
        "Contract: GLOBEX License Agreement\nSection: N/A\n\n")


def test_index_chunks_stats_batches_and_payload(chunks):
    embedder = FakeEmbedder()
    client = new_client()
    stats = index_chunks(client, COLLECTION, chunks, embedder, cache=None,
                         contextual_header=True, batch_size=3, show_progress=False)
    assert {k: stats[k] for k in ("indexed", "cached", "embedded", "empty_sparse")} == {
        "indexed": 8, "cached": 0, "embedded": 8, "empty_sparse": 0}
    assert stats["seconds"] >= 0
    assert [len(call) for call in embedder.passage_calls] == [3, 3, 2]
    assert embedder.passage_calls[0][0] == embedded_text(chunks[0], True)
    assert client.count(COLLECTION).count == 8

    record = client.retrieve(COLLECTION, [point_id(chunks[3].chunk_id)], with_vectors=True)[0]
    assert record.payload == chunks[3].payload()
    assert record.payload["text"] == chunks[3].text  # raw text, no header
    assert set(record.vector) == {"dense", "sparse"}


def test_reindex_is_idempotent(chunks):
    client = new_client(chunks)
    index_chunks(client, COLLECTION, chunks, FakeEmbedder(), cache=None,
                 contextual_header=False, show_progress=False)
    assert client.count(COLLECTION).count == len(chunks)


def test_cache_skip_path(chunks):
    cache = FakeCache()
    client = new_client()
    first = index_chunks(client, COLLECTION, chunks, FakeEmbedder(), cache=cache,
                         contextual_header=True, batch_size=4, show_progress=False)
    assert (first["cached"], first["embedded"]) == (0, 8)
    assert len(cache.store) == 8

    create_collection(client, COLLECTION, dense_dim=DIM, recreate=True)
    embedder = FakeEmbedder()
    second = index_chunks(client, COLLECTION, chunks, embedder, cache=cache,
                          contextual_header=True, batch_size=4, show_progress=False)
    assert (second["indexed"], second["cached"], second["embedded"]) == (8, 8, 0)
    assert embedder.passage_calls == []
    assert client.count(COLLECTION).count == 8

    extra = chunks[0].model_copy(update={"chunk_id": "new_chunk", "text": "Brand new clause."})
    third = index_chunks(client, COLLECTION, [*chunks, extra], embedder, cache=cache,
                         contextual_header=True, show_progress=False)
    assert (third["cached"], third["embedded"]) == (8, 1)
    assert embedder.passage_calls == [[embedded_text(extra, True)]]

    # a different embedded text (no header) is a different cache key
    fourth = index_chunks(client, COLLECTION, chunks, FakeEmbedder(), cache=cache,
                          contextual_header=False, show_progress=False)
    assert (fourth["cached"], fourth["embedded"]) == (0, 8)


def test_identical_texts_embedded_once(chunks):
    twins = [chunks[0], chunks[0].model_copy(update={"chunk_id": "twin"})]
    embedder = FakeEmbedder()
    stats = index_chunks(new_client(), COLLECTION, twins, embedder, cache=None,
                         contextual_header=False, show_progress=False)
    assert embedder.passage_calls == [[chunks[0].text]]
    assert (stats["indexed"], stats["embedded"]) == (2, 2)


def test_empty_sparse_vector_is_omitted(chunks):
    stop_only = chunks[0].model_copy(update={"chunk_id": "stop_only", "text": "the of and"})
    client = new_client()
    stats = index_chunks(client, COLLECTION, [*chunks, stop_only], FakeEmbedder(), cache=None,
                         contextual_header=False, show_progress=False)
    assert stats["empty_sparse"] == 1
    record = client.retrieve(COLLECTION, [point_id("stop_only")], with_vectors=True)[0]
    assert set(record.vector) == {"dense"}
    dense = DenseRetriever(client, COLLECTION).search(_query("the of and").dense[0], top_k=1)
    assert _ids(dense) == ["stop_only"]


def test_index_rejects_duplicate_ids_and_bad_batch_size(chunks):
    client = new_client()
    with pytest.raises(ValueError, match="unique"):
        index_chunks(client, COLLECTION, [chunks[0], chunks[0]], FakeEmbedder(), None, False,
                     show_progress=False)
    with pytest.raises(ValueError, match="batch_size"):
        index_chunks(client, COLLECTION, chunks, FakeEmbedder(), None, False, batch_size=0,
                     show_progress=False)
    assert index_chunks(client, COLLECTION, [], FakeEmbedder(), None, False,
                        show_progress=False)["indexed"] == 0


# --------------------------------------------------------------------------- #
# dense / sparse legs
# --------------------------------------------------------------------------- #

def test_sparse_exact_keyword_finds_rare_term(indexed):
    results = SparseRetriever(indexed, COLLECTION).search(_query("Zanzibar").sparse[0], top_k=10)
    assert _ids(results) == [make_chunk_id(ACME, 3)]
    hit = results[0]
    assert hit.sparse_rank == 1 and hit.sparse_score == pytest.approx(1.0)
    assert hit.dense_score is None and hit.dense_rank is None
    assert hit.document_id == ACME and hit.section_title == "Confidentiality"
    assert "Zanzibar" in hit.text


def test_sparse_scores_are_dot_products_and_ranked(indexed):
    results = SparseRetriever(indexed, COLLECTION).search(
        _query("terminate agreement").sparse[0], top_k=10)
    assert results[0].chunk_id == make_chunk_id(ACME, 2)  # both terms
    assert [c.sparse_rank for c in results] == list(range(1, len(results) + 1))
    scores = [c.sparse_score for c in results]
    assert scores == sorted(scores, reverse=True)


def test_dense_retrieval(indexed, chunks):
    target = chunks[6]
    results = DenseRetriever(indexed, COLLECTION).search(_query(target.text).dense[0], top_k=5)
    assert results[0].chunk_id == target.chunk_id
    assert results[0].dense_score == pytest.approx(1.0, abs=1e-5)
    assert [c.dense_rank for c in results] == [1, 2, 3, 4, 5]
    assert [c.dense_score for c in results] == sorted((c.dense_score for c in results),
                                                     reverse=True)
    assert all(c.sparse_score is None and c.rrf_score is None for c in results)
    first = results[0]
    assert (first.start_char, first.end_char, first.chunk_index) == (
        target.start_char, target.end_char, target.chunk_index)
    assert first.display_name == target.display_name


def test_dense_query_shapes(indexed, chunks):
    retriever = DenseRetriever(indexed, COLLECTION)
    vector = _query(chunks[0].text).dense
    assert _ids(retriever.search(vector, top_k=2)) == _ids(retriever.search(vector[0], top_k=2))
    assert _ids(retriever.search(vector[0].tolist(), top_k=1)) == [chunks[0].chunk_id]
    with pytest.raises(ValueError, match="single vector"):
        retriever.search(np.vstack([vector, vector]), top_k=2)


def test_document_id_filter_restricts_results(indexed):
    dense = DenseRetriever(indexed, COLLECTION)
    sparse = SparseRetriever(indexed, COLLECTION)
    query = _query("governed by the laws of Delaware")
    scoped = dense.search(query.dense[0], top_k=10, document_id=GLOBEX)
    assert len(scoped) == 4 and {c.document_id for c in scoped} == {GLOBEX}
    assert len(dense.search(query.dense[0], top_k=10)) == 8
    assert sparse.search(_query("Zanzibar").sparse[0], top_k=10, document_id=GLOBEX) == []
    assert _ids(sparse.search(query.sparse[0], top_k=1, document_id=GLOBEX)) == [
        make_chunk_id(GLOBEX, 1)]
    assert dense.search(query.dense[0], top_k=5, document_id="unknown_doc") == []


def test_leg_top_k_handling(indexed):
    dense = DenseRetriever(indexed, COLLECTION)
    vector = _query("agreement").dense[0]
    assert len(dense.search(vector, top_k=3)) == 3
    assert len(dense.search(vector, top_k=100)) == 8
    assert dense.search(vector, top_k=0) == []
    with pytest.raises(ValueError, match="top_k"):
        dense.search(vector, top_k=-1)


def test_tied_scores_rank_by_chunk_id_in_both_legs(chunks):
    base = chunks[1]
    twins = [base.model_copy(update={"chunk_id": f"twin_{i}"}) for i in (5, 3, 9, 1, 7, 2)]
    client = new_client(twins)  # identical texts -> bit-identical vectors -> exact ties
    query = _query(base.text)
    expected = ["twin_1", "twin_2", "twin_3", "twin_5", "twin_7", "twin_9"]
    legs = ((DenseRetriever(client, COLLECTION), query.dense[0], "dense"),
            (SparseRetriever(client, COLLECTION), query.sparse[0], "sparse"))
    for retriever, vector, leg in legs:
        full = retriever.search(vector, top_k=6)
        assert _ids(full) == expected
        assert len({getattr(c, f"{leg}_score") for c in full}) == 1
        assert [getattr(c, f"{leg}_rank") for c in full] == [1, 2, 3, 4, 5, 6]
        assert _ids(retriever.search(vector, top_k=3)) == expected[:3]


class TieScramblingClient:
    """``query_points`` stub: score-desc hits, ties in REVERSE chunk_id order, cut at limit."""

    def __init__(self, scored: list[tuple[str, float]]) -> None:
        self.scored = scored
        self.calls: list[dict] = []

    def query_points(self, **kwargs) -> SimpleNamespace:
        self.calls.append(kwargs)
        by_id_desc = sorted(self.scored, key=lambda item: item[0], reverse=True)
        ordered = sorted(by_id_desc, key=lambda item: -item[1])[:kwargs["limit"]]
        return SimpleNamespace(points=[
            models.ScoredPoint(id=point_id(cid), version=0, score=score,
                               payload={"chunk_id": cid, "document_id": "doc", "text": cid,
                                        "start_char": 0, "end_char": len(cid)})
            for cid, score in ordered])


def test_ties_at_the_cut_are_all_fetched_before_truncating():
    scored = [("a_top", 0.9), *[(f"tie_{i}", 0.5) for i in (4, 1, 3, 2, 5)], ("z_low", 0.1)]
    client = TieScramblingClient(scored)
    hits = search_named_vector(client, COLLECTION, [1.0], using="dense", top_k=3,
                               document_id=None, score_field="dense_score",
                               rank_field="dense_rank")
    assert _ids(hits) == ["a_top", "tie_1", "tie_2"]
    assert [c.dense_rank for c in hits] == [1, 2, 3]
    assert [call["limit"] for call in client.calls] == [4, 8]  # grew past the tied cut

    strict_cut = TieScramblingClient(scored)
    hits = search_named_vector(strict_cut, COLLECTION, [1.0], using="dense", top_k=1,
                               document_id=None, score_field="dense_score",
                               rank_field="dense_rank")
    assert _ids(hits) == ["a_top"] and [call["limit"] for call in strict_cut.calls] == [2]


def test_dense_leg_is_exact_search_by_default():
    client = TieScramblingClient([("a", 0.9), ("b", 0.1)])
    DenseRetriever(client, COLLECTION).search(np.ones(4), top_k=1)
    DenseRetriever(client, COLLECTION, exact=False).search(np.ones(4), top_k=1)
    SparseRetriever(client, COLLECTION).search(SparseVector.from_dict({1: 1.0}), top_k=1)
    params = [call["search_params"] for call in client.calls]
    assert params[0] == models.SearchParams(exact=True)
    assert params[1:] == [None, None]
    assert [call["using"] for call in client.calls] == ["dense", "dense", "sparse"]


def test_empty_sparse_query_returns_nothing(indexed):
    client = MagicMock(wraps=indexed)
    assert SparseRetriever(client, COLLECTION).search(SparseVector(), top_k=10) == []
    assert _query("the of and").sparse[0].is_empty()
    client.query_points.assert_not_called()


# --------------------------------------------------------------------------- #
# hybrid retriever
# --------------------------------------------------------------------------- #

CFG = {"dense_top_k": 6, "sparse_top_k": 6, "fused_top_k": 5, "rerank_top_k": 3, "rrf_k": 60,
       "rrf_weights": {"dense": 1.0, "sparse": 1.0}}
LATENCY_KEYS = {"embedding", "dense_search", "sparse_search", "fusion", "reranking", "total"}


def _hybrid(client, reranker=None, cfg=CFG, **kwargs):
    embedder = FakeEmbedder()
    return embedder, HybridRetriever(embedder, client, COLLECTION, reranker=reranker,
                                     retrieval_cfg=cfg, **kwargs)


def test_hybrid_with_reranker_populates_every_trace(indexed):
    reranker = FakeReranker()
    embedder, retriever = _hybrid(indexed, reranker)
    question = "Which law governs the agreement with Zanzibar confidentiality?"
    result = retriever.retrieve(question)

    assert embedder.query_calls == [[question]]
    assert result.mode == "hybrid" and result.reranked is True
    assert result.scope == "global" and result.document_filter is None
    assert len(result.dense_results) == 6 and len(result.sparse_results) > 0
    expected_rrf = reciprocal_rank_fusion(
        {"dense": result.dense_results, "sparse": result.sparse_results}, k=60,
        weights={"dense": 1.0, "sparse": 1.0}, top_k=5)
    assert result.rrf_results == expected_rrf
    assert [c.rrf_rank for c in result.rrf_results] == [1, 2, 3, 4, 5]

    dense_pos = {cid: i for i, cid in enumerate(_ids(result.dense_results), start=1)}
    sparse_pos = {cid: i for i, cid in enumerate(_ids(result.sparse_results), start=1)}
    for chunk in result.rrf_results:
        assert chunk.dense_rank == dense_pos.get(chunk.chunk_id)
        assert chunk.sparse_rank == sparse_pos.get(chunk.chunk_id)

    assert reranker.calls == [(question, _ids(result.rrf_results), 3)]
    assert result.chunks == result.reranked_results
    assert [c.rerank_rank for c in result.chunks] == [1, 2, 3]
    assert set(_ids(result.chunks)) <= set(_ids(result.rrf_results))
    assert all(c.rrf_rank is not None for c in result.chunks)
    assert set(result.latency_ms) == LATENCY_KEYS
    assert all(v >= 0 for v in result.latency_ms.values())
    assert result.latency_ms["total"] >= result.latency_ms["embedding"]


def test_hybrid_without_reranker(indexed):
    _, retriever = _hybrid(indexed, FakeReranker())
    result = retriever.retrieve("terminate agreement notice", use_reranker=False)
    assert result.reranked is False and result.reranked_results == []
    assert result.chunks == result.rrf_results[:3]
    assert result.latency_ms["reranking"] == 0.0
    assert set(result.latency_ms) == LATENCY_KEYS


@pytest.mark.parametrize("mode", ["dense", "sparse"])
def test_single_leg_modes(indexed, mode):
    reranker = FakeReranker()
    embedder, retriever = _hybrid(indexed, reranker)
    result = retriever.retrieve("governing law agreement", mode=mode)
    leg = result.dense_results if mode == "dense" else result.sparse_results
    other = result.sparse_results if mode == "dense" else result.dense_results
    assert len(embedder.query_calls) == 1
    assert leg and other == [] and result.rrf_results == []
    assert reranker.calls[0][1] == _ids(leg[:5])
    assert len(result.chunks) == 3 and result.chunks == result.reranked_results
    skipped = "sparse_search" if mode == "dense" else "dense_search"
    assert result.latency_ms[skipped] == 0.0 and result.latency_ms["fusion"] == 0.0

    plain = retriever.retrieve("governing law agreement", mode=mode, use_reranker=False)
    assert plain.chunks == (plain.dense_results if mode == "dense"
                            else plain.sparse_results)[:3]


def test_top_k_handling(indexed):
    reranker = FakeReranker()
    _, retriever = _hybrid(indexed, reranker)
    assert len(retriever.retrieve("agreement", top_k=2).chunks) == 2
    assert reranker.calls[-1][2] == 2
    assert len(retriever.retrieve("agreement", use_reranker=False, top_k=4).chunks) == 4
    assert len(retriever.retrieve("agreement", use_reranker=False, top_k=50).chunks) == 5
    assert retriever.retrieve("agreement", use_reranker=False, top_k=0).chunks == []
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("agreement", top_k=-1)


def test_default_config_and_partial_override(indexed):
    _, retriever = _hybrid(indexed, cfg={"rerank_top_k": 2})
    assert retriever.cfg == {**DEFAULT_RETRIEVAL_CFG, "rerank_top_k": 2}
    result = retriever.retrieve("agreement", use_reranker=False)
    assert len(result.dense_results) == 8 and len(result.chunks) == 2


def test_empty_sparse_query_in_hybrid(indexed):
    _, retriever = _hybrid(indexed)
    result = retriever.retrieve("the of and", use_reranker=False)
    assert result.sparse_results == []
    assert _ids(result.rrf_results) == _ids(result.dense_results)[:5]


def test_contract_scope(indexed):
    _, retriever = _hybrid(indexed, FakeReranker())
    result = retriever.retrieve("governed laws termination", document_id=ACME)
    assert result.scope == "contract" and result.document_filter == ACME
    for stage in (result.dense_results, result.sparse_results, result.rrf_results,
                  result.chunks):
        assert {c.document_id for c in stage} == {ACME}


def test_invalid_arguments(indexed):
    _, retriever = _hybrid(indexed)
    with pytest.raises(ValueError, match="no reranker"):
        retriever.retrieve("agreement")
    with pytest.raises(ValueError, match="mode"):
        retriever.retrieve("agreement", mode="bm25", use_reranker=False)


def test_query_logger_writes_trace_without_text(indexed, tmp_path):
    logger = QueryLogger(tmp_path / "queries.jsonl")
    _, retriever = _hybrid(indexed, FakeReranker(), query_logger=logger)
    result = retriever.retrieve("Zanzibar formula", document_id=ACME)
    (row,) = read_jsonl(tmp_path / "queries.jsonl")
    assert row["question"] == "Zanzibar formula" and row["collection"] == COLLECTION
    assert row["scope"] == "contract" and set(row["latency_ms"]) == LATENCY_KEYS
    assert [c["chunk_id"] for c in row["chunks"]] == _ids(result.chunks)
    assert [c["chunk_id"] for c in row["rrf_results"]] == _ids(result.rrf_results)
    assert "Zanzibar formula strictly" not in json.dumps(row)
    for stage in ("chunks", "dense_results", "sparse_results", "rrf_results",
                  "reranked_results"):
        assert all("text" not in c for c in row[stage])

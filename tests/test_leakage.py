"""Leakage guards: annotations never reach embedded text, Qdrant payloads, or retrieval APIs."""
from __future__ import annotations

import inspect
import json

import pytest

from src.chunking.chunk_utils import WhitespaceTokenCounter
from src.chunking.clause_chunker import ClauseChunker
from src.data.cuad_loader import make_display_name, make_document_id
from src.data.schemas import (
    ALLOWED_PAYLOAD_KEYS,
    AnnotationRecord,
    Chunk,
    ContractDocument,
    RetrievalResult,
    RetrievedChunk,
)
from src.retrieval.dense_retriever import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse_retriever import SparseRetriever
from src.vectorstore.collection import create_collection
from src.vectorstore.indexer import embedded_text, index_chunks
from src.vectorstore.qdrant_client import get_client
from tests.test_reranker import FakeModel, FakeTokenizer
from tests.test_retrieval import COLLECTION, DIM, FakeEmbedder

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")

FORBIDDEN_NAME_PARTS = ("annotation", "category", "label", "gold", "answer", "relevan",
                        "split", "span", "qa_id", "query_id")

CONTRACT_TEXTS = {
    "ACMECORP_01_02_2003-EX-10-SUPPLY AGREEMENT": (
        "SUPPLY AGREEMENT\n\n"
        "This Supply Agreement is entered into by Acme Corp and Beta LLC on January 2, 2003.\n\n"
        "1. GOVERNING LAW\n\n"
        "This Agreement shall be governed by the laws of the State of Delaware without regard "
        "to conflicts principles.\n\n"
        "2. TERM\n\n"
        "The initial term is five years and renews automatically for successive one year "
        "periods unless terminated.\n\n"
        "3. EXCLUSIVITY\n\n"
        "Supplier shall sell the products only to Buyer within the territory during the term "
        "of this Agreement.\n"),
    "GLOBEXINC_05_06_2010-EX-10.2-LICENSE AGREEMENT": (
        "LICENSE AGREEMENT\n\n"
        "This License Agreement is made between Globex Inc and Initech Ltd.\n\n"
        "4. LIMITATION OF LIABILITY\n\n"
        + " ".join(f"In no event shall either party be liable for indirect damages item {i}."
                   for i in range(8))
        + "\n\n5. ASSIGNMENT\n\nLicensee may not assign this Agreement without prior written "
          "consent of Licensor.\n"),
}

# (title, category, answer substring). Several categories never occur in the contract text.
ANNOTATED = [
    ("ACMECORP_01_02_2003-EX-10-SUPPLY AGREEMENT", "Parties", "Acme Corp and Beta LLC"),
    ("ACMECORP_01_02_2003-EX-10-SUPPLY AGREEMENT", "Agreement Date", "January 2, 2003"),
    ("ACMECORP_01_02_2003-EX-10-SUPPLY AGREEMENT", "Governing Law",
     "governed by the laws of the State of Delaware"),
    ("ACMECORP_01_02_2003-EX-10-SUPPLY AGREEMENT", "Renewal Term",
     "renews automatically for successive one year periods"),
    ("ACMECORP_01_02_2003-EX-10-SUPPLY AGREEMENT", "Exclusivity",
     "sell the products only to Buyer"),
    ("GLOBEXINC_05_06_2010-EX-10.2-LICENSE AGREEMENT", "Cap On Liability",
     "In no event shall either party be liable for indirect damages item 5."),
    ("GLOBEXINC_05_06_2010-EX-10.2-LICENSE AGREEMENT", "Anti-Assignment",
     "Licensee may not assign this Agreement"),
]
ABSENT_CATEGORIES = ("Agreement Date", "Renewal Term", "Cap On Liability", "Anti-Assignment",
                     "Parties", "Non-Compete", "Most Favored Nation", "Uncapped Liability")


def _documents() -> list[ContractDocument]:
    return [ContractDocument(document_id=make_document_id(title), title=title,
                             display_name=make_display_name(title), raw_text=text,
                             normalized_text=text)
            for title, text in CONTRACT_TEXTS.items()]


def _annotations(documents: list[ContractDocument]) -> list[AnnotationRecord]:
    by_title = {doc.title: doc for doc in documents}
    records = []
    for i, (title, category, answer) in enumerate(ANNOTATED):
        doc = by_title[title]
        start = doc.raw_text.index(answer)
        records.append(AnnotationRecord(
            annotation_id=f"q{i}__0", qa_id=f"q{i}", document_id=doc.document_id,
            category=category,
            question=f'Highlight the parts (if any) of this contract related to "{category}".',
            answer_text=answer, original_start=start, original_end=start + len(answer),
            normalized_start=start, normalized_end=start + len(answer),
            normalized_answer_text=answer))
    return records


@pytest.fixture()
def corpus() -> tuple[list[ContractDocument], list[AnnotationRecord], list[Chunk]]:
    documents = _documents()
    chunker = ClauseChunker(WhitespaceTokenCounter(), target_tokens=20, max_tokens=40,
                            overlap_tokens=5, min_tokens=3)
    chunks = [chunk for doc in documents for chunk in chunker.chunk(doc)]
    return documents, _annotations(documents), chunks


def test_fixture_exercises_the_leakage_cases(corpus):
    documents, annotations, chunks = corpus
    all_text = "\n".join(doc.normalized_text for doc in documents).lower()
    assert {a.category for a in annotations} & set(ABSENT_CATEGORIES)
    assert all(category.lower() not in all_text for category in ABSENT_CATEGORIES)
    assert "governing law" in all_text  # a category that does occur in the contract itself
    # a chunk whose section title comes from a heading outside its own text
    assert any(c.section_title and c.section_title not in c.text for c in chunks)


def test_embedded_text_contains_only_display_name_section_and_text(corpus):
    documents, annotations, chunks = corpus
    doc_by_id = {doc.document_id: doc for doc in documents}
    for chunk in chunks:
        doc = doc_by_id[chunk.document_id]
        assert chunk.text == doc.normalized_text[chunk.start_char:chunk.end_char]
        assert embedded_text(chunk, contextual_header=False) == chunk.text
        embedded = embedded_text(chunk, contextual_header=True)
        assert embedded.endswith(chunk.text)
        header_values = [line.split(": ", 1)[1]
                         for line in embedded[:-len(chunk.text)].splitlines() if line]
        # every header value is derived from the CUAD title or the document text itself
        assert header_values == [make_display_name(doc.title), chunk.section_title or "N/A"]
        if chunk.section_title:  # chunker-detected heading from the document itself
            assert chunk.section_title in doc.normalized_text

        allowed_source = " ".join(
            [chunk.display_name, chunk.section_title or "", chunk.text]).lower()
        for flag in (False, True):
            embedded = embedded_text(chunk, flag).lower()
            for record in annotations:
                if record.category.lower() not in allowed_source:
                    assert record.category.lower() not in embedded
                if record.answer_text.lower() not in allowed_source:
                    assert record.answer_text.lower() not in embedded
                assert record.question.lower() not in embedded


def test_indexed_texts_and_payloads_are_annotation_free(corpus):
    _, annotations, chunks = corpus
    embedder = FakeEmbedder()
    client = get_client(":memory:")
    create_collection(client, COLLECTION, dense_dim=DIM)
    index_chunks(client, COLLECTION, chunks, embedder, cache=None, contextual_header=True,
                 show_progress=False)

    sent = [text.lower() for call in embedder.passage_calls for text in call]
    assert len(sent) == len(chunks)
    for text in sent:
        for category in ABSENT_CATEGORIES:
            assert category.lower() not in text

    records, _ = client.scroll(COLLECTION, limit=1000, with_payload=True)
    assert len(records) == len(chunks)
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    for record in records:
        assert set(record.payload) <= ALLOWED_PAYLOAD_KEYS
        chunk = by_id[record.payload["chunk_id"]]
        assert record.payload["text"] == chunk.text  # raw text, no header
        serialized = json.dumps(record.payload).lower()
        for category in ABSENT_CATEGORIES:
            assert category.lower() not in serialized
        for forbidden in ("category", "answer", "gold", "relevant", "split", "annotation"):
            assert not any(forbidden in key for key in record.payload)
    assert {a.document_id for a in annotations} <= {r.payload["document_id"] for r in records}


def test_reranker_passages_are_annotation_free(corpus):
    _, annotations, chunks = corpus
    client = get_client(":memory:")
    create_collection(client, COLLECTION, dense_dim=DIM)
    index_chunks(client, COLLECTION, chunks, FakeEmbedder(), cache=None, contextual_header=True,
                 show_progress=False)
    tokenizer = FakeTokenizer()
    reranker = CrossEncoderReranker("fake/reranker", device="cpu", model=FakeModel(),
                                    tokenizer=tokenizer)
    retriever = HybridRetriever(FakeEmbedder(), client, COLLECTION, reranker=reranker)
    question = "What law governs this contract? (Contract: ACMECORP Supply Agreement)"
    result = retriever.retrieve(question)

    queries = [q for qs, _, _ in tokenizer.pair_calls for q in qs]
    passages = [p for _, ps, _ in tokenizer.pair_calls for p in ps]
    assert set(queries) == {question}
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    assert sorted(passages) == sorted(embedded_text(by_id[c.chunk_id], True)
                                      for c in result.rrf_results)
    for passage in (p.lower() for p in passages):
        for category in ABSENT_CATEGORIES:
            assert category.lower() not in passage
        for record in annotations:
            assert record.question.lower() not in passage


class _LeakyChunk(Chunk):
    def payload(self) -> dict:
        return {**super().payload(), "category": "Governing Law"}


def test_indexer_rejects_non_whitelisted_payload(corpus):
    _, _, chunks = corpus
    leaky = _LeakyChunk(**chunks[0].model_dump())
    embedder = FakeEmbedder()
    client = get_client(":memory:")
    create_collection(client, COLLECTION, dense_dim=DIM)
    with pytest.raises(ValueError, match="leakage"):
        index_chunks(client, COLLECTION, [chunks[1], leaky], embedder, cache=None,
                     contextual_header=True, show_progress=False)
    assert embedder.passage_calls == []
    assert client.count(COLLECTION).count == 0


def _params(func) -> list[str]:
    return [name for name in inspect.signature(func).parameters if name != "self"]


def test_retrieval_and_indexing_signatures_accept_no_annotation_arguments():
    assert _params(HybridRetriever.retrieve) == [
        "question", "mode", "use_reranker", "top_k", "document_id"]
    assert _params(index_chunks) == [
        "client", "collection", "chunks", "embedder", "cache", "contextual_header",
        "batch_size", "dense_name", "sparse_name", "show_progress"]
    assert _params(embedded_text) == ["chunk", "contextual_header"]
    checked = [HybridRetriever.__init__, HybridRetriever.retrieve, index_chunks, embedded_text,
               DenseRetriever.search, SparseRetriever.search, CrossEncoderReranker.__init__,
               CrossEncoderReranker.score, CrossEncoderReranker.rerank,
               CrossEncoderReranker.passage_text]
    for func in checked:
        params = inspect.signature(func).parameters.values()
        assert all(p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params), func
        for name in _params(func):
            assert not any(part in name for part in FORBIDDEN_NAME_PARTS), (func, name)


def test_retrieval_schemas_have_no_annotation_fields():
    for model in (RetrievedChunk, RetrievalResult):
        for name in model.model_fields:
            assert not any(part in name for part in FORBIDDEN_NAME_PARTS), (model, name)

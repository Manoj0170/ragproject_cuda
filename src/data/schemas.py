"""Shared data contracts for the CUAD hybrid RAG system.

Two strictly separated worlds live here:

* The RETRIEVAL side (ContractDocument, Chunk, RetrievedChunk, RetrievalResult,
  GeneratedAnswer). Nothing on this side may carry annotation-derived data.
* The EVALUATION side (AnnotationRecord, BenchmarkQuery, ChunkRelevance).
  Annotations are ground truth: they may be remapped onto normalized text and
  onto chunk ids so retrieval can be scored, but they never influence
  embeddings, Qdrant retrieval, RRF, reranking, or answer generation.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Split = Literal["train", "dev", "test"]
# Clause-aware chunking is the only strategy (fixed-size chunking was removed by the owner).
# The name is kept as provenance metadata on chunks, relevance files, and collection names.
ChunkingStrategy = Literal["clause"]
CHUNKING_STRATEGY: ChunkingStrategy = "clause"
RetrievalMode = Literal["dense", "sparse", "hybrid"]
RetrievalScope = Literal["global", "contract"]
QueryStyle = Literal["natural", "natural_with_contract", "cuad_original"]

# Payload keys that are allowed in Qdrant. Anything else (categories, gold spans,
# relevance labels, split, answer offsets) is forbidden to prevent leakage.
ALLOWED_PAYLOAD_KEYS = frozenset({
    "chunk_id",
    "document_id",
    "display_name",
    "chunk_index",
    "section_title",
    "text",
    "start_char",
    "end_char",
    "token_count",
    "previous_chunk_id",
    "next_chunk_id",
    "chunking_strategy",
})


# --------------------------------------------------------------------------- #
# Retrieval side
# --------------------------------------------------------------------------- #

class ContractDocument(BaseModel):
    """A CUAD contract after normalization. Contains NO annotations."""

    document_id: str                 # deterministic slug of the CUAD title
    title: str                       # CUAD "title" exactly as in CUAD_v1.json
    display_name: str                # humanized name, e.g. "LIMEENERGYCO Distributor Agreement"
    raw_text: str                    # CUAD "context" exactly (annotation offsets index this)
    normalized_text: str
    metadata: dict = Field(default_factory=dict)  # e.g. {"source": "CUAD"}


class Chunk(BaseModel):
    """One retrievable unit. Offsets index ContractDocument.normalized_text."""

    chunk_id: str                    # f"{document_id}_chunk_{chunk_index:04d}"
    document_id: str
    display_name: str
    chunk_index: int
    section_title: str | None = None
    text: str                        # == normalized_text[start_char:end_char]
    start_char: int
    end_char: int
    token_count: int
    previous_chunk_id: str | None = None
    next_chunk_id: str | None = None
    chunking_strategy: ChunkingStrategy = "clause"

    def payload(self) -> dict:
        """Qdrant payload: whitelisted, annotation-free fields only."""
        data = self.model_dump()
        return {k: data[k] for k in ALLOWED_PAYLOAD_KEYS if k in data}


class RetrievedChunk(BaseModel):
    """A chunk returned by retrieval, with per-stage scores and ranks (1-based)."""

    chunk_id: str
    document_id: str
    display_name: str = ""
    chunk_index: int = 0
    section_title: str | None = None
    text: str
    start_char: int
    end_char: int
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_rank: int | None = None
    rerank_rank: int | None = None


class RetrievalResult(BaseModel):
    """Full retrieval trace for one question (supports logging + error analysis)."""

    question: str
    mode: RetrievalMode
    reranked: bool
    scope: RetrievalScope = "global"
    document_filter: str | None = None
    chunks: list[RetrievedChunk]                       # final ordered list
    dense_results: list[RetrievedChunk] = Field(default_factory=list)
    sparse_results: list[RetrievedChunk] = Field(default_factory=list)
    rrf_results: list[RetrievedChunk] = Field(default_factory=list)
    reranked_results: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    # keys: embedding, dense_search, sparse_search, fusion, reranking, total


class GeneratedAnswer(BaseModel):
    """Structured, grounded answer. Source ids are validated against provided chunks."""

    question: str
    answer: str
    supported: bool
    source_chunk_ids: list[str] = Field(default_factory=list)    # validated subset
    document_ids: list[str] = Field(default_factory=list)        # derived from valid sources
    invalid_source_ids: list[str] = Field(default_factory=list)  # ids the LLM invented
    model: str = ""
    raw_response: str = ""
    parse_error: str | None = None
    latency_ms: float = 0.0


# --------------------------------------------------------------------------- #
# Evaluation side (ground truth) - never passed to retrieval or generation
# --------------------------------------------------------------------------- #

class AnnotationRecord(BaseModel):
    """One annotated answer span for one CUAD question in one contract."""

    annotation_id: str               # f"{qa_id}__{answer_index}"
    qa_id: str                       # CUAD qas "id"
    document_id: str
    category: str                    # e.g. "Governing Law"
    question: str                    # original CUAD templated question
    answer_text: str                 # exactly as annotated
    original_start: int              # into raw_text
    original_end: int                # exclusive
    normalized_start: int            # into normalized_text
    normalized_end: int              # exclusive
    normalized_answer_text: str      # normalized_text[normalized_start:normalized_end]
    alignment_ok: bool = True        # raw_text[original_start:original_end] == answer_text
    alignment_note: str | None = None


class BenchmarkQuery(BaseModel):
    """One evaluation item = one answerable-or-not CUAD question for one contract."""

    query_id: str                    # CUAD qas "id" (unique per contract x category)
    document_id: str
    display_name: str
    category: str
    split: Split
    cuad_question: str               # original templated question
    natural_question: str            # category-level natural rewrite (phrasing only)
    is_answerable: bool
    annotation_ids: list[str] = Field(default_factory=list)
    answer_texts: list[str] = Field(default_factory=list)   # normalized answer texts

    def question_for(self, style: QueryStyle) -> str:
        if style == "cuad_original":
            return self.cuad_question
        if style == "natural_with_contract":
            return f"{self.natural_question} (Contract: {self.display_name})"
        return self.natural_question


class ChunkRelevance(BaseModel):
    """Ground-truth mapping of one query onto one chunking strategy's chunks."""

    query_id: str
    document_id: str
    chunking_strategy: ChunkingStrategy
    relevant_chunk_ids: list[str] = Field(default_factory=list)       # any span overlap
    span_containing_chunk_ids: list[str] = Field(default_factory=list)  # a span fully inside
    spans_split_across_chunks: bool = False   # some span is contained by no single chunk
    alignment_errors: int = 0

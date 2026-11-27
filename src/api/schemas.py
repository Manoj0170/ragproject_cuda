"""Request and response models of the HTTP API (spec section 8).

Requests reject unknown fields, so a client cannot smuggle in a document filter: the API
only exposes global retrieval over every indexed contract (the contract-scoped search is an
evaluation diagnostic, available from the CLI only). ``top_k`` defaults and its upper bound
come from the served config, so they are resolved per request in ``src.api.routes``.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.data.schemas import RetrievalMode

MAX_QUESTION_CHARS = 2000


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class RetrieveRequest(_Request):
    top_k: int | None = Field(
        default=None, ge=1,
        description="number of chunks returned (default: retrieval.rerank_top_k; at most "
                    "retrieval.fused_top_k, the candidate pool)")
    mode: RetrievalMode | None = Field(
        default=None, description="dense | sparse | hybrid (default: retrieval.mode)")
    use_reranker: bool | None = Field(
        default=None, description="rerank the candidates (default: retrieval.use_reranker)")


class AskRequest(_Request):
    top_k: int | None = Field(
        default=None, ge=1,
        description="number of retrieved chunks given to the LLM as context (default: "
                    "generation.context_chunks; at most retrieval.fused_top_k)")


class SourceOut(BaseModel):
    chunk_id: str
    document_id: str
    display_name: str
    section_title: str | None
    text: str


class ChunkOut(SourceOut):
    """A retrieved chunk with its final rank and the score and rank of every stage it saw."""

    rank: int
    chunk_index: int
    start_char: int
    end_char: int
    dense_score: float | None
    sparse_score: float | None
    rrf_score: float | None
    rerank_score: float | None
    dense_rank: int | None
    sparse_rank: int | None
    rrf_rank: int | None
    rerank_rank: int | None


class RetrieveResponse(BaseModel):
    question: str
    mode: RetrievalMode
    reranked: bool
    chunks: list[ChunkOut]
    latency_ms: dict[str, float]


class AskResponse(BaseModel):
    answer: str
    supported: bool
    sources: list[SourceOut] = Field(
        description="the retrieved chunks the answer cites (validated ids), in citation order")
    document_ids: list[str]
    invalid_source_ids: list[str] = Field(
        description="ids the LLM cited that were not among the chunks it was given")
    latency_ms: dict[str, float]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    qdrant: Literal["reachable", "unreachable"]
    collection: str
    points: int | None
    models: dict[str, str | None]
    llm_api_key_configured: bool
    detail: str | None = None

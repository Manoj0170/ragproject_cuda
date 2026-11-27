"""Pydantic models shared across the pipeline."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Annotation(BaseModel):
    id: str
    question: str
    category: str
    answers: list[dict] = Field(default_factory=list)
    is_impossible: bool = False


class Contract(BaseModel):
    contract_id: str
    name: str
    text: str
    split: Literal["train", "dev", "test"] = "train"
    annotations: list[Annotation] = Field(default_factory=list)


class Chunk(BaseModel):
    contract_id: str
    contract_name: str
    chunk_id: str
    text: str
    start_char: int
    end_char: int
    section_heading: str | None = None
    clause_categories: list[str] = Field(default_factory=list)
    contains_answer: bool = False
    split: Literal["train", "dev", "test"] = "train"


class RetrievedChunk(BaseModel):
    contract_id: str
    contract_name: str
    chunk_id: str
    text: str
    start_char: int
    end_char: int
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class Answer(BaseModel):
    status: Literal["answered", "not_found", "uncertain"]
    answer: str
    clause_category: str | None = None
    supporting_quote: str | None = None
    cited_chunk_ids: list[str] = Field(default_factory=list)
    evidence_strength: Literal["strong", "moderate", "weak"] = "moderate"

    @field_validator("cited_chunk_ids")
    @classmethod
    def _dedupe(cls, v):
        return list(dict.fromkeys(v))

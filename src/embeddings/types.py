"""Shared embedding value types (contract between embeddings, vectorstore, retrieval).

Owned centrally so the embedder and the retrieval/indexing code agree on shapes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SparseVector:
    """Learned lexical weights: unique token ids (python int) with positive float weights."""

    indices: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.values):
            raise ValueError("SparseVector indices and values must have equal length")
        if len(set(self.indices)) != len(self.indices):
            raise ValueError("SparseVector indices must be unique")

    def is_empty(self) -> bool:
        return not self.indices

    def as_dict(self) -> dict[int, float]:
        return dict(zip(self.indices, self.values, strict=True))

    @classmethod
    def from_dict(cls, weights: dict[int, float]) -> SparseVector:
        items = sorted((int(k), float(v)) for k, v in weights.items())
        return cls([k for k, _ in items], [v for _, v in items])


@dataclass
class EmbeddingOutput:
    """Batch output of BGE-M3: dense (n, 1024) float32 L2-normalized + n sparse vectors."""

    dense: np.ndarray
    sparse: list[SparseVector]

    def __post_init__(self) -> None:
        if self.dense.ndim != 2:
            raise ValueError("dense must be a 2-D array (n, dim)")
        if self.dense.shape[0] != len(self.sparse):
            raise ValueError("dense rows and sparse vectors must have the same count")

    def __len__(self) -> int:
        return len(self.sparse)

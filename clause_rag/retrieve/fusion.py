"""Reciprocal Rank Fusion of dense and sparse candidate lists."""
from collections import defaultdict

from clause_rag.config import settings
from clause_rag.schemas import RetrievedChunk


def reciprocal_rank_fusion(dense: list[RetrievedChunk], sparse: list[RetrievedChunk],
                           top_k: int = settings.TOP_K_FUSED,
                           rrf_k: int = settings.RRF_K) -> list[RetrievedChunk]:
    scores = defaultdict(float)
    by_id = {}
    for rank, chunk in enumerate(dense, start=1):
        m = by_id.setdefault(chunk.chunk_id, chunk.model_copy(deep=True))
        m.dense_score = chunk.dense_score
        scores[chunk.chunk_id] += 1.0 / (rrf_k + rank)
    for rank, chunk in enumerate(sparse, start=1):
        m = by_id.setdefault(chunk.chunk_id, chunk.model_copy(deep=True))
        m.sparse_score = chunk.sparse_score
        scores[chunk.chunk_id] += 1.0 / (rrf_k + rank)
    for cid, s in scores.items():
        by_id[cid].rrf_score = s
    return sorted(by_id.values(), key=lambda c: c.rrf_score or 0.0,
                  reverse=True)[:top_k]

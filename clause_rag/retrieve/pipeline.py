"""Hybrid retrieval: dense + BM25 -> RRF -> BGE rerank -> top-k."""

from clause_rag.config import settings
from clause_rag.embeddings.dense import DenseEmbedder
from clause_rag.embeddings.sparse_bm25 import BM25Encoder
from clause_rag.retrieve.fusion import reciprocal_rank_fusion
from clause_rag.retrieve.rerank import Reranker
from clause_rag.schemas import RetrievedChunk
from clause_rag.store.qdrant_store import QdrantStore


class HybridRetriever:
    def __init__(self, store: QdrantStore | None = None,
                 embedder: DenseEmbedder | None = None,
                 bm25: BM25Encoder | None = None,
                 reranker: Reranker | None = None,
                 use_reranker: bool = True):
        self.store = store or QdrantStore()
        self.embedder = embedder or DenseEmbedder()
        self.bm25 = bm25 or BM25Encoder.load()
        self.use_reranker = use_reranker
        self.reranker = reranker or (Reranker() if use_reranker else None)

    def fuse(self, query: str, contract_id: str | None = None,
             categories: list[str] | None = None,
             split: str | None = None,
             top_k: int = settings.TOP_K_FUSED) -> list[RetrievedChunk]:
        dense = self.store.search_dense(
            self.embedder.embed_query(query), settings.TOP_K_DENSE,
            contract_id=contract_id, categories=categories, split=split)
        sparse = self.store.search_sparse(
            self.bm25.encode_query(query), settings.TOP_K_SPARSE,
            contract_id=contract_id, categories=categories, split=split)
        return reciprocal_rank_fusion(dense, sparse, top_k=top_k)

    def retrieve(self, query: str, contract_id: str | None = None,
                 categories: list[str] | None = None,
                 split: str | None = None,
                 top_k: int = settings.TOP_K_RERANK) -> list[RetrievedChunk]:
        fused = self.fuse(query, contract_id, categories, split,
                          top_k=settings.TOP_K_FUSED)
        if self.reranker is None:
            return fused[:top_k]
        return self.reranker.rerank(query, fused, top_k=top_k)

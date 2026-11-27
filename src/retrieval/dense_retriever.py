"""Dense (BGE-M3 CLS vector) search over the named ``dense`` Qdrant vector (spec section 5)."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from qdrant_client import QdrantClient

from src.data.schemas import RetrievedChunk
from src.vectorstore.collection import search_named_vector


class DenseRetriever:
    """Dense leg. ``exact=True`` (default) brute-forces the search instead of using Qdrant's
    approximate HNSW index, so evaluation results do not change when the index is rebuilt
    (cheap at CUAD scale: ~15k points)."""

    def __init__(self, client: QdrantClient, collection: str, vector_name: str = "dense",
                 exact: bool = True):
        self.client = client
        self.collection = collection
        self.vector_name = vector_name
        self.exact = exact

    def search(self, query_dense: np.ndarray | Sequence[float], top_k: int,
               document_id: str | None = None) -> list[RetrievedChunk]:
        """Top-``top_k`` chunks by cosine similarity; sets ``dense_score``/``dense_rank``.

        ``query_dense`` is one vector, shape (dim,) or (1, dim). ``document_id`` restricts the
        search to one contract (contract-scoped diagnostic only). Ties rank by chunk_id.
        """
        vector = np.asarray(query_dense, dtype=np.float32)
        if vector.ndim == 2 and vector.shape[0] == 1:
            vector = vector[0]
        if vector.ndim != 1:
            raise ValueError(f"query_dense must be a single vector, got shape {vector.shape}")
        return search_named_vector(self.client, self.collection, vector.tolist(),
                                   using=self.vector_name, top_k=top_k,
                                   document_id=document_id, score_field="dense_score",
                                   rank_field="dense_rank", exact=self.exact)

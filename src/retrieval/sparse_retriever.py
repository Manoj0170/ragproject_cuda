"""Learned-sparse (BGE-M3 lexical weights) search over the named ``sparse`` Qdrant vector.

Qdrant scores a sparse query by the dot product over shared token ids, which is exactly the
BGE-M3 lexical score (collection modifier NONE, no IDF). See spec section 5.
"""
from __future__ import annotations

from qdrant_client import QdrantClient, models

from src.data.schemas import RetrievedChunk
from src.embeddings.types import SparseVector
from src.vectorstore.collection import search_named_vector


class SparseRetriever:
    def __init__(self, client: QdrantClient, collection: str, vector_name: str = "sparse"):
        self.client = client
        self.collection = collection
        self.vector_name = vector_name

    def search(self, query_sparse: SparseVector, top_k: int,
               document_id: str | None = None) -> list[RetrievedChunk]:
        """Top-``top_k`` chunks by lexical score; sets ``sparse_score``/``sparse_rank``.

        An empty sparse query matches nothing, so it returns [] without calling Qdrant.
        Ties rank by chunk_id.
        """
        if query_sparse.is_empty():
            return []
        query = models.SparseVector(indices=list(query_sparse.indices),
                                    values=list(query_sparse.values))
        return search_named_vector(self.client, self.collection, query,
                                   using=self.vector_name, top_k=top_k,
                                   document_id=document_id, score_field="sparse_score",
                                   rank_field="sparse_rank")

"""Qdrant hybrid vector store: named dense + sparse vectors with metadata filters."""
import hashlib

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from clause_rag.config import settings
from clause_rag.embeddings.sparse_bm25 import BM25Encoder
from clause_rag.schemas import Chunk, RetrievedChunk


def _point_id(chunk_id: str) -> int:
    return int(hashlib.sha256(chunk_id.encode()).hexdigest()[:16], 16) & 0x7FFFFFFFFFFFFFFF


class QdrantStore:
    def __init__(self, collection: str = settings.COLLECTION):
        self.collection = collection
        self.client = QdrantClient(
            url=f"http://{settings.QDRANT_HOST}:{settings.QDRANT_PORT}")

    def create(self, dim: int = settings.DENSE_DIM, recreate: bool = False) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection in existing:
            if not recreate:
                return
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={settings.DENSE_VECTOR: VectorParams(
                size=dim, distance=Distance.COSINE)},
            sparse_vectors_config={settings.SPARSE_VECTOR: SparseVectorParams(
                index=SparseIndexParams(on_disk=False))},
        )
        for field in ("contract_id", "split", "clause_categories"):
            self.client.create_payload_index(
                collection_name=self.collection, field_name=field,
                field_type="keyword")

    def upsert(self, chunks: list[Chunk], dense_vectors: np.ndarray,
               bm25: BM25Encoder, batch_size: int = 128) -> None:
        buf: list[PointStruct] = []
        for chunk, dvec in zip(chunks, dense_vectors):
            idx, val = bm25.encode_document(chunk.text)
            buf.append(PointStruct(
                id=_point_id(chunk.chunk_id),
                vector={settings.DENSE_VECTOR: dvec.tolist(),
                        settings.SPARSE_VECTOR: SparseVector(indices=idx, values=val)},
                payload=chunk.model_dump(),
            ))
            if len(buf) >= batch_size:
                self.client.upsert(collection_name=self.collection, points=buf)
                buf = []
        if buf:
            self.client.upsert(collection_name=self.collection, points=buf)

    def _filter(self, contract_id, categories, split) -> Filter | None:
        must = []
        if contract_id:
            must.append(FieldCondition(key="contract_id",
                                       match=MatchValue(value=contract_id)))
        if categories:
            for c in categories:
                must.append(FieldCondition(key="clause_categories",
                                           match=MatchValue(value=c)))
        if split:
            must.append(FieldCondition(key="split", match=MatchValue(value=split)))
        return Filter(must=must) if must else None

    def search_dense(self, query_vector: np.ndarray, top_k: int,
                     contract_id: str | None = None,
                     categories: list[str] | None = None,
                     split: str | None = None) -> list[RetrievedChunk]:
        res = self.client.query_points(
            collection_name=self.collection,
            query=query_vector.flatten().tolist(),
            using=settings.DENSE_VECTOR,
            query_filter=self._filter(contract_id, categories, split),
            limit=top_k, with_payload=True)
        return [self._to_chunk(p, dense=p.score) for p in res.points]

    def search_sparse(self, sparse_vector: tuple[list[int], list[float]], top_k: int,
                      contract_id: str | None = None,
                      categories: list[str] | None = None,
                      split: str | None = None) -> list[RetrievedChunk]:
        indices, values = sparse_vector
        if not indices:
            return []
        res = self.client.query_points(
            collection_name=self.collection,
            query=SparseVector(indices=indices, values=values),
            using=settings.SPARSE_VECTOR,
            query_filter=self._filter(contract_id, categories, split),
            limit=top_k, with_payload=True)
        return [self._to_chunk(p, sparse=p.score) for p in res.points]

    @staticmethod
    def _to_chunk(point, dense=None, sparse=None) -> RetrievedChunk:
        p = point.payload
        return RetrievedChunk(
            contract_id=p["contract_id"], contract_name=p["contract_name"],
            chunk_id=p["chunk_id"], text=p["text"],
            start_char=p["start_char"], end_char=p["end_char"],
            dense_score=dense, sparse_score=sparse)

    def count(self) -> int:
        return self.client.count(collection_name=self.collection).count

"""Qdrant collection schema and single-leg search helpers (spec section 4, RESEARCH section 4).

One point per chunk: a named COSINE dense vector plus a named sparse vector (modifier NONE,
since BGE-M3 lexical weights are already learned weights), and a keyword payload index on
``document_id`` (created before ingest) for the contract-scoped diagnostic filter.
Search results are deterministic: ties are broken by chunk_id.
"""
from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient, models

from src.data.schemas import RetrievedChunk

DOCUMENT_ID_FIELD = "document_id"
# Local Qdrant can return identical dense vectors with tiny floating jitter in cosine scores.
# Treat those as ties so deterministic chunk_id ordering survives across local/server modes.
SCORE_TIE_DECIMALS = 12
# RetrievedChunk fields read back from a point payload (the rest of the payload is ignored).
_CHUNK_FIELDS = ("chunk_id", "document_id", "display_name", "chunk_index", "section_title",
                 "text", "start_char", "end_char")


def collection_exists(client: QdrantClient, name: str) -> bool:
    return client.collection_exists(name)


def delete_collection(client: QdrantClient, name: str) -> bool:
    """Delete ``name`` if it exists; True if a collection was deleted."""
    if not client.collection_exists(name):
        return False
    return bool(client.delete_collection(name))


def create_collection(client: QdrantClient, name: str, dense_dim: int = 1024,
                      dense_name: str = "dense", sparse_name: str = "sparse",
                      recreate: bool = False) -> None:
    """Create the hybrid collection and its ``document_id`` keyword index.

    An existing collection is dropped when ``recreate`` is True; otherwise it is kept after
    checking that its vector schema matches (ValueError if not), and a missing
    ``document_id`` index is created (e.g. after a crash between the two creation calls).
    """
    if client.collection_exists(name):
        if not recreate:
            _check_schema(client, name, dense_dim, dense_name, sparse_name)
            _ensure_document_index(client, name)
            return
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={dense_name: models.VectorParams(size=dense_dim,
                                                        distance=models.Distance.COSINE)},
        sparse_vectors_config={sparse_name: models.SparseVectorParams(
            modifier=models.Modifier.NONE)},
    )
    _ensure_document_index(client, name)


def _check_schema(client: QdrantClient, name: str, dense_dim: int, dense_name: str,
                  sparse_name: str) -> None:
    params = client.get_collection(name).config.params
    vectors = params.vectors if isinstance(params.vectors, dict) else {}
    dense = vectors.get(dense_name)
    if (dense is None or dense.size != dense_dim
            or dense.distance != models.Distance.COSINE):
        raise ValueError(f"collection {name!r} has no COSINE dense vector {dense_name!r} "
                         f"of size {dense_dim}; use recreate=True")
    sparse = (params.sparse_vectors or {}).get(sparse_name)
    # BGE-M3 lexical weights are already learned weights: an IDF modifier rescales them.
    if sparse is None or sparse.modifier not in (None, models.Modifier.NONE):
        raise ValueError(f"collection {name!r} has no sparse vector {sparse_name!r} with "
                         "modifier NONE; use recreate=True")


def _ensure_document_index(client: QdrantClient, name: str) -> None:
    """Create the ``document_id`` keyword index unless it exists (ValueError if mistyped).

    Local mode never reports payload indexes (they are no-ops there), so it always issues the
    idempotent create call.
    """
    index = client.get_collection(name).payload_schema.get(DOCUMENT_ID_FIELD)
    if index is None:
        client.create_payload_index(collection_name=name, field_name=DOCUMENT_ID_FIELD,
                                    field_schema=models.PayloadSchemaType.KEYWORD)
    elif index.data_type != models.PayloadSchemaType.KEYWORD:
        raise ValueError(f"collection {name!r} indexes {DOCUMENT_ID_FIELD!r} as "
                         f"{index.data_type}, not keyword; use recreate=True")


def document_filter(document_id: str | None) -> models.Filter | None:
    """Filter restricting a search to one contract (None -> global search)."""
    if document_id is None:
        return None
    return models.Filter(must=[models.FieldCondition(
        key=DOCUMENT_ID_FIELD, match=models.MatchValue(value=document_id))])


def search_named_vector(client: QdrantClient, collection: str,
                        query: list[float] | models.SparseVector, using: str, top_k: int,
                        document_id: str | None, score_field: str, rank_field: str,
                        exact: bool = False) -> list[RetrievedChunk]:
    """Run one ``query_points`` leg and convert hits to RetrievedChunks.

    Hits are ordered by (score desc, chunk_id asc), so equal scores (e.g. identical embedded
    texts) rank the same in local and server mode. Qdrant's own order among ties is
    engine-internal, so the fetch limit grows until the last fetched score is strictly below
    the ``top_k``-th score (or the collection is exhausted): every point tied at the cut
    competes on chunk_id. Scores must be higher-is-better (COSINE / sparse dot product).
    ``exact`` disables approximate (HNSW) search. ``score_field``/``rank_field`` name the
    RetrievedChunk attributes that receive the Qdrant score and the 1-based rank.
    """
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if top_k == 0:
        return []
    search_params = models.SearchParams(exact=True) if exact else None
    limit = top_k + 1
    while True:
        points = client.query_points(collection_name=collection, query=query, using=using,
                                     query_filter=document_filter(document_id),
                                     search_params=search_params, limit=limit,
                                     with_payload=True).points
        if len(points) < limit or _tie_score(points[-1].score) < _tie_score(
                points[top_k - 1].score):
            break
        limit *= 2
    ranked = sorted(points, key=lambda p: (-_tie_score(p.score),
                                           (p.payload or {}).get("chunk_id", "")))
    return [_to_chunk(point.payload or {}, {score_field: _tie_score(point.score),
                                            rank_field: rank})
            for rank, point in enumerate(ranked[:top_k], start=1)]


def _tie_score(score: float) -> float:
    return round(float(score), SCORE_TIE_DECIMALS)


def _to_chunk(payload: dict[str, Any], scores: dict[str, float | int]) -> RetrievedChunk:
    fields = {key: payload[key] for key in _CHUNK_FIELDS if key in payload}
    return RetrievedChunk(**fields, **scores)

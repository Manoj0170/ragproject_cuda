"""Embed processed chunks with BGE-M3 and index them into Qdrant (plan section 14, spec section 9).

Reads ``chunks/chunks_<strategy>.jsonl`` written by scripts/prepare_data.py, creates the
hybrid collection (named dense + sparse vectors, ``document_id`` keyword index), and
upserts one point per chunk. Vectors are cached under ``<processed_dir>/embeddings``, so an
interrupted or repeated run only embeds what is missing. With ``--recreate`` every missing
vector is embedded and cached BEFORE the old collection is dropped, so a model that fails to
load leaves the existing index intact and the rebuilt collection fills from the cache quickly.
A run record with stats, timings, model, point count read back from Qdrant, redacted config
and git commit is written to ``<outputs_dir>/metrics/index_<collection>_<timestamp>.json``.
Exit codes: 2 for missing, invalid or stale inputs and model-loading failures, 3 when Qdrant
is unreachable.

Usage: python scripts/build_index.py [--collection NAME]
                                     [--recreate] [--limit N] [--batch-size N]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

from qdrant_client import QdrantClient
from tqdm import tqdm

from src import factory
from src.config import collection_name, load_config, redacted, resolve_path
from src.data.schemas import Chunk
from src.utils.io import write_json
from src.utils.logging import get_logger
from src.utils.run_meta import git_commit, run_id, utc_timestamp
from src.vectorstore.collection import create_collection
from src.vectorstore.indexer import PassageEmbedder, VectorCache, embedded_text, index_chunks

logger = get_logger("build_index")

EXIT_INPUT_ERROR = 2
EXIT_QDRANT_UNREACHABLE = 3


class ScriptError(Exception):
    """A failure reported as a one-line message (no traceback) with an exit code."""

    def __init__(self, message: str, exit_code: int = EXIT_INPUT_ERROR) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collection", default=None,
                        help="Qdrant collection (default: <qdrant.collection_prefix>_clause)")
    parser.add_argument("--recreate", action="store_true",
                        help="drop and recreate the collection before indexing")
    parser.add_argument("--limit", type=_positive_int, default=None,
                        help="only index the chunks of the first N contracts (file order)")
    parser.add_argument("--batch-size", type=_positive_int, default=None,
                        help="chunks per embed + upsert batch (default: "
                             "indexing.upsert_batch_size)")
    return parser.parse_args(argv)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return number


def first_documents(chunks: list[Chunk], limit: int | None) -> list[Chunk]:
    """Chunks of the first ``limit`` distinct documents, in file order (all when None)."""
    if limit is None:
        return chunks
    kept: set[str] = set()
    selected = []
    for chunk in chunks:
        if chunk.document_id not in kept:
            if len(kept) == limit:
                break
            kept.add(chunk.document_id)
        selected.append(chunk)
    return selected


def _load_chunks(cfg: Mapping[str, Any], strategy: str, limit: int | None) -> list[Chunk]:
    path = factory.processed_paths(cfg).chunks(strategy)
    if not path.is_file():
        raise ScriptError(f"{path} not found; run: python scripts/prepare_data.py")
    try:
        chunks = factory.load_chunks(cfg, strategy)
    except (FileNotFoundError, ValueError) as exc:  # bad rows, missing or stale manifest
        raise ScriptError(f"invalid chunks file: {exc}") from exc
    chunks = first_documents(chunks, limit)
    if not chunks:
        raise ScriptError(f"no {strategy} chunks to index; rerun scripts/prepare_data.py")
    return chunks


def _connect(cfg: Mapping[str, Any]) -> QdrantClient:
    client = factory.build_qdrant(cfg)
    try:
        client.get_collections()
    except Exception as exc:  # any transport/HTTP failure means we cannot index
        raise ScriptError(
            f"Qdrant is unreachable at {cfg['qdrant']['url']} ({type(exc).__name__}: {exc}); "
            "start it with `docker compose up -d qdrant` or set QDRANT_URL",
            EXIT_QDRANT_UNREACHABLE) from exc
    return client


@contextmanager
def _embedding_errors(cfg: Mapping[str, Any]) -> Iterator[None]:
    """Report an OSError (model files missing from the HF cache, disk errors) as ScriptError."""
    try:
        yield
    except OSError as exc:
        raise ScriptError(
            f"embedding with {cfg['embedding']['model']!r} failed ({type(exc).__name__}: "
            f"{exc}). With HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')} the model files "
            "must already be in the local Hugging Face cache (set HF_HUB_OFFLINE=0 to "
            "download them)") from exc


def embed_uncached(chunks: list[Chunk], embedder: PassageEmbedder, cache: VectorCache,
                   contextual_header: bool, batch_size: int) -> int:
    """Embed and cache every chunk whose vectors are not cached; returns how many chunks.

    Uses the embedded text, cache keys and batches of ``index_chunks``, so indexing these
    chunks afterwards reads every vector from the cache.
    """
    embedded = 0
    with tqdm(total=len(chunks), desc="embed before recreate", unit="chunk") as progress:
        for start in range(0, len(chunks), batch_size):
            texts = [embedded_text(chunk, contextual_header)
                     for chunk in chunks[start:start + batch_size]]
            keys = [cache.key(text) for text in texts]
            found = cache.get_many(list(dict.fromkeys(keys)))
            missing = {key: text for key, text in zip(keys, texts, strict=True)
                       if key not in found}
            if missing:
                output = embedder.encode_passages(list(missing.values()))
                cache.put_many({key: (output.dense[i], output.sparse[i])
                                for i, key in enumerate(missing)})
            embedded += sum(key not in found for key in keys)
            progress.update(len(texts))
    return embedded


def _record_path(cfg: Mapping[str, Any], name: str) -> Path:
    """``<outputs_dir>/metrics/<name>.json``, suffixed ``_2``, ``_3``... instead of overwriting."""
    metrics = resolve_path(cfg["paths"]["outputs_dir"]) / "metrics"
    path, n = metrics / f"{name}.json", 2
    while path.exists():
        path, n = metrics / f"{name}_{n}.json", n + 1
    return path


def run(cfg: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Index the chunks and write the run record; returns that record."""
    started = time.perf_counter()
    strategy = factory.strategy_for(cfg)
    collection = args.collection or collection_name(cfg)
    batch_size = args.batch_size or cfg["indexing"]["upsert_batch_size"]
    contextual_header = cfg["indexing"]["contextual_header"]
    qdrant = cfg["qdrant"]

    chunks = _load_chunks(cfg, strategy, args.limit)
    documents = len({c.document_id for c in chunks})
    logger.info("indexing %d %s chunks from %d contracts into %r", len(chunks), strategy,
                documents, collection)
    client = _connect(cfg)

    embedder = factory.build_embedder(cfg)
    with _embedding_errors(cfg):
        dim = embedder.dim
    try:
        cache = factory.build_embedding_cache(cfg, strategy, fingerprint=embedder.fingerprint)
    except ValueError as exc:  # cache fingerprint mismatch
        raise ScriptError(str(exc)) from exc
    setup_seconds = time.perf_counter() - started

    embedded_first, embed_started = 0, time.perf_counter()
    if args.recreate:  # fill the cache while the old collection still serves queries
        with _embedding_errors(cfg):
            embedded_first = embed_uncached(chunks, embedder, cache, contextual_header,
                                            batch_size)
    embed_seconds = time.perf_counter() - embed_started
    try:
        create_collection(client, collection, dense_dim=dim,
                          dense_name=qdrant["dense_vector_name"],
                          sparse_name=qdrant["sparse_vector_name"], recreate=args.recreate)
    except ValueError as exc:  # collection schema mismatch
        raise ScriptError(str(exc)) from exc

    with _embedding_errors(cfg):
        stats = index_chunks(client, collection, chunks, embedder, cache,
                             contextual_header=contextual_header, batch_size=batch_size,
                             dense_name=qdrant["dense_vector_name"],
                             sparse_name=qdrant["sparse_vector_name"], show_progress=True)
    # count what this run embedded, including the pass before the collection was recreated
    stats = {**stats, "cached": stats["cached"] - embedded_first,
             "embedded": stats["embedded"] + embedded_first}
    points = client.count(collection_name=collection, exact=True).count
    if points != len(chunks):
        logger.warning("collection %r holds %d points but %d chunks were indexed; use "
                       "--recreate for an index of exactly these chunks", collection, points,
                       len(chunks))

    path = _record_path(cfg, run_id(f"index_{collection}"))
    record = {
        "run_id": path.stem,
        "timestamp": utc_timestamp(),
        "git_commit": git_commit(),
        "collection": collection,
        "strategy": strategy,
        "qdrant_url": qdrant["url"],
        "recreate": args.recreate,
        "limit_contracts": args.limit,
        "batch_size": batch_size,
        "contextual_header": contextual_header,
        "embedding": {"model": cfg["embedding"]["model"], "dim": dim,
                      "device": str(embedder.device), "fingerprint": embedder.fingerprint},
        "input": {"chunks_file": str(factory.processed_paths(cfg).chunks(strategy)),
                  "contracts": documents, "chunks": len(chunks)},
        "stats": stats,
        "points_in_collection": points,
        "embedding_cache": {"directory": str(cache.directory), "entries": len(cache)},
        "timings_seconds": {"setup": round(setup_seconds, 3),
                            "embed_before_recreate": round(embed_seconds, 3),
                            "indexing": stats["seconds"],
                            "total": round(time.perf_counter() - started, 3)},
        "config": redacted(dict(cfg)),
    }
    write_json(path, record)
    logger.info("%d points in %r; run record written to %s", points, collection, path)
    return record


def main(argv: list[str] | None = None, cfg: Mapping[str, Any] | None = None) -> int:
    args = parse_args(argv)
    cfg = cfg if cfg is not None else load_config()
    logging.getLogger().setLevel(str(cfg["logging"]["level"]).upper())
    logging.getLogger("httpx").setLevel(logging.WARNING)   # one INFO line per Qdrant request
    try:
        run(cfg, args)
    except ScriptError as exc:
        logger.error("%s", exc)
        return exc.exit_code
    return 0


if __name__ == "__main__":
    sys.exit(main())

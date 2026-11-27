#!/usr/bin/env python3
"""Ingest CUAD contracts into the ClauseRAG hybrid index.

Usage:
    python -m clause_rag.cli.ingest --recreate --limit 510
"""
import argparse
import json

from tqdm import tqdm

from clause_rag.config import settings
from clause_rag.embeddings.dense import DenseEmbedder
from clause_rag.embeddings.sparse_bm25 import BM25Encoder
from clause_rag.ingest.chunker import ClauseChunker
from clause_rag.ingest.loader import load_contracts
from clause_rag.ingest.metadata import tag_chunks
from clause_rag.ingest.normalize import normalize
from clause_rag.store.qdrant_store import QdrantStore


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest CUAD into ClauseRAG")
    ap.add_argument("--limit", type=int, default=settings.CONTRACT_LIMIT)
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--save-chunks", action="store_true")
    args = ap.parse_args()

    settings.ensure_dirs()
    print(f"Loading up to {args.limit} contracts from {settings.CUAD_JSON}")
    contracts = load_contracts(limit=args.limit)
    print(f"  loaded {len(contracts)} contracts")

    chunker = ClauseChunker()
    all_chunks = []
    splits = {"train": 0, "dev": 0, "test": 0}
    with_answers = 0

    for c in tqdm(contracts, desc="Chunking"):
        text = normalize(c.text)
        chunks = tag_chunks(chunker.chunk(text, c.contract_id, c.name), c.annotations)
        for ck in chunks:
            ck.split = c.split
        splits[c.split] += len(chunks)
        with_answers += sum(1 for ck in chunks if ck.contains_answer)
        all_chunks.extend(chunks)

    print(f"  total chunks: {len(all_chunks)}  (with answer spans: {with_answers})")
    print(f"  split chunks: {splits}")

    if args.save_chunks:
        with open(settings.CHUNKS_PATH, "w", encoding="utf-8") as f:
            for ck in all_chunks:
                f.write(json.dumps(ck.model_dump()) + "\n")

    print("Fitting BM25 vocabulary...")
    bm25 = BM25Encoder.fit(ck.text for ck in all_chunks)
    bm25.save()
    print(f"  vocab size: {len(bm25.vocab)}  avgdl: {bm25.avgdl:.1f}")

    print(f"Loading dense embedder ({settings.DENSE_MODEL})...")
    embedder = DenseEmbedder()
    print("Embedding chunks...")
    dense = embedder.embed_documents([ck.text for ck in all_chunks], show_progress=True)

    print("Creating Qdrant collection and upserting...")
    store = QdrantStore()
    store.create(dim=embedder.dim, recreate=args.recreate)
    store.upsert(all_chunks, dense, bm25)
    print(f"Done. Collection '{settings.COLLECTION}' holds {store.count()} points.")


if __name__ == "__main__":
    main()

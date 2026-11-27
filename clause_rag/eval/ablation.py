#!/usr/bin/env python3
"""Retrieval-only ablation to find the best pool / rerank configuration.

Runs the 'answered' golden items through several retrieval configs and reports
hit@k, recall@k and MRR for each. No generation, so it is fast.

Usage:
    python -m clause_rag.eval.ablation --out data/reports/ablation.json
"""
import argparse
import json

from tqdm import tqdm

from clause_rag.config import settings
from clause_rag.embeddings.dense import DenseEmbedder
from clause_rag.embeddings.sparse_bm25 import BM25Encoder
from clause_rag.eval.metrics import (
    context_precision_rank_aware,
    context_recall,
    hit_at_k,
    mean,
    reciprocal_rank,
)
from clause_rag.ingest.chunker import ClauseChunker
from clause_rag.ingest.loader import load_contracts
from clause_rag.ingest.metadata import gold_chunk_ids
from clause_rag.ingest.normalize import normalize
from clause_rag.retrieve.fusion import reciprocal_rank_fusion
from clause_rag.retrieve.rerank import Reranker
from clause_rag.store.qdrant_store import QdrantStore

CONFIGS = [
    # (label, dense_k, sparse_k, fused_k, use_rerank)
    ("fusion-only  20/20/30", 20, 20, 30, False),
    ("fusion-only  50/50/60", 50, 50, 60, False),
    ("fusion-only  80/80/100", 80, 80, 100, False),
    ("rerank       20/20/30", 20, 20, 30, True),
    ("rerank       50/50/60", 50, 50, 60, True),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Retrieval ablation")
    ap.add_argument("--golden", default=str(settings.GOLDEN_PATH))
    ap.add_argument("--k-values", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--out", default="data/reports/ablation.json")
    args = ap.parse_args()

    with open(args.golden, encoding="utf-8") as f:
        golden = [json.loads(x) for x in f if x.strip()]
    items = [g for g in golden if g["scope"] == "single" and g["expected"] == "answered"]

    contracts = {c.contract_id: c for c in load_contracts()}
    chunker = ClauseChunker()
    cache: dict = {}

    def chunks_for(cid):
        if cid not in cache:
            c = contracts[cid]
            cache[cid] = chunker.chunk(normalize(c.text), c.contract_id, c.name)
        return cache[cid]

    store = QdrantStore()
    embedder = DenseEmbedder()
    bm25 = BM25Encoder.load()
    reranker = Reranker()
    max_k = max(args.k_values)

    # Precompute gold + query vectors once (shared across configs).
    prepared = []
    for it in items:
        cid, cat = it["contract_id"], it["category"]
        chunks = chunks_for(cid)
        anns = [a for a in contracts[cid].annotations if a.category == cat]
        gold = gold_chunk_ids(chunks, anns)
        if gold:
            prepared.append((it, cid, gold))

    results = {}
    for label, dk, sk, fk, use_rr in CONFIGS:
        hits = {k: [] for k in args.k_values}
        recs = {k: [] for k in args.k_values}
        mrrs, aps = [], []
        for it, cid, gold in tqdm(prepared, desc=label, leave=False):
            q = it["question"]
            dense = store.search_dense(embedder.embed_query(q), dk, contract_id=cid)
            sparse = store.search_sparse(bm25.encode_query(q), sk, contract_id=cid)
            fused = reciprocal_rank_fusion(dense, sparse, top_k=fk)
            final = reranker.rerank(q, fused, top_k=max_k) if use_rr else fused[:max_k]
            ids = [c.chunk_id for c in final]
            for k in args.k_values:
                hits[k].append(hit_at_k(ids, gold, k))
                recs[k].append(context_recall(ids, gold, k))
            mrrs.append(reciprocal_rank(ids, gold))
            aps.append(context_precision_rank_aware(ids, gold, max_k))

        results[label] = {
            "mrr": mean(mrrs),
            "rank_aware_cp": mean(aps),
            **{f"hit@{k}": mean(hits[k]) for k in args.k_values},
            **{f"recall@{k}": mean(recs[k]) for k in args.k_values},
        }
        print(f"\n{label}")
        print(f"  MRR {results[label]['mrr']:.4f}  rank-aware CP "
              f"{results[label]['rank_aware_cp']:.4f}")
        print("  " + "  ".join(f"hit@{k} {results[label][f'hit@{k}']:.3f}"
                               for k in args.k_values))
        print("  " + "  ".join(f"rec@{k} {results[label][f'recall@{k}']:.3f}"
                               for k in args.k_values))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    best = max(results, key=lambda x: results[x]["mrr"])
    print(f"\nBEST by MRR: {best}  ({results[best]['mrr']:.4f})")
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()

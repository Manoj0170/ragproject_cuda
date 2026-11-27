#!/usr/bin/env python3
"""Diagnose WHY gold chunks are missed, before trying to fix retrieval.

For each answered golden item it asks:
  - is the gold chunk reachable at all (present in the wide candidate pool)?
  - if reachable but not in top-k, it is a RANKING failure
  - if unreachable even at pool size 100, it is a REPRESENTATION failure
    (embedding/BM25 simply do not match it)
  - does dense or sparse find it? (tells us which leg is weak)
  - how big is the gold chunk, and does the gold span straddle chunks?

Usage: python -m clause_rag.eval.diagnose
"""
import argparse
import json
from collections import Counter

from tqdm import tqdm

from clause_rag.config import settings
from clause_rag.embeddings.dense import DenseEmbedder
from clause_rag.embeddings.sparse_bm25 import BM25Encoder
from clause_rag.ingest.chunker import ClauseChunker
from clause_rag.ingest.loader import load_contracts
from clause_rag.ingest.metadata import gold_chunk_ids
from clause_rag.ingest.normalize import normalize
from clause_rag.retrieve.fusion import reciprocal_rank_fusion
from clause_rag.retrieve.rerank import Reranker
from clause_rag.store.qdrant_store import QdrantStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(settings.GOLDEN_PATH))
    ap.add_argument("--wide", type=int, default=100)
    ap.add_argument("--out", default="data/reports/diagnosis.json")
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

    tally = Counter()
    rows = []
    gold_sizes, span_straddle, contract_sizes = [], 0, []

    for it in tqdm(items, desc="Diagnosing"):
        cid, cat, q = it["contract_id"], it["category"], it["question"]
        chunks = chunks_for(cid)
        contract_sizes.append(len(chunks))
        anns = [a for a in contracts[cid].annotations if a.category == cat]
        gold = gold_chunk_ids(chunks, anns)
        if not gold:
            continue

        by_id = {c.chunk_id: c for c in chunks}
        for g in gold:
            if g in by_id:
                gold_sizes.append(len(by_id[g].text))
        # does any single gold span cover >1 chunk? (span straddles boundary)
        for ann in anns:
            for a in ann.answers:
                s, t = a.get("answer_start", -1), a.get("text", "")
                if s < 0 or not t:
                    continue
                covering = [c for c in chunks
                            if max(c.start_char, s) < min(c.end_char, s + len(t))]
                if len(covering) > 1:
                    span_straddle += 1

        dense = store.search_dense(embedder.embed_query(q), args.wide, contract_id=cid)
        sparse = store.search_sparse(bm25.encode_query(q), args.wide, contract_id=cid)
        dense_ids = [c.chunk_id for c in dense]
        sparse_ids = [c.chunk_id for c in sparse]

        in_dense = bool(gold & set(dense_ids))
        in_sparse = bool(gold & set(sparse_ids))
        reachable = in_dense or in_sparse

        fused = reciprocal_rank_fusion(dense[:20], sparse[:20], top_k=30)
        final = reranker.rerank(q, fused, top_k=10)
        top_ids = [c.chunk_id for c in final]
        hit5 = bool(gold & set(top_ids[:5]))

        if not reachable:
            verdict = "REPRESENTATION (never retrieved even at pool=100)"
        elif hit5:
            verdict = "OK (in top-5)"
        else:
            verdict = "RANKING (reachable but ranked out of top-5)"
        tally[verdict] += 1

        # best rank achievable in either leg
        best = None
        for lst in (dense_ids, sparse_ids):
            for i, x in enumerate(lst, 1):
                if x in gold:
                    best = i if best is None else min(best, i)
                    break
        rows.append({"category": cat, "verdict": verdict, "in_dense": in_dense,
                     "in_sparse": in_sparse, "best_pool_rank": best})

    n = sum(tally.values())
    print("\n=== WHY GOLD CHUNKS ARE MISSED ===")
    for v, c in tally.most_common():
        print(f"  {c:3d}/{n}  ({c/n:6.1%})  {v}")

    dense_only = sum(1 for r in rows if r["in_dense"] and not r["in_sparse"])
    sparse_only = sum(1 for r in rows if r["in_sparse"] and not r["in_dense"])
    both = sum(1 for r in rows if r["in_sparse"] and r["in_dense"])
    neither = sum(1 for r in rows if not r["in_sparse"] and not r["in_dense"])
    print("\n=== WHICH RETRIEVER FINDS THE GOLD (pool=100) ===")
    print(f"  both legs   : {both}")
    print(f"  dense only  : {dense_only}")
    print(f"  sparse only : {sparse_only}")
    print(f"  neither     : {neither}")

    ranks = [r["best_pool_rank"] for r in rows if r["best_pool_rank"]]
    if ranks:
        ranks.sort()
        print("\n=== BEST RANK OF GOLD IN A SINGLE LEG ===")
        print(f"  median {ranks[len(ranks)//2]}   "
              f"<=5: {sum(1 for x in ranks if x<=5)}   "
              f"<=20: {sum(1 for x in ranks if x<=20)}   "
              f">20: {sum(1 for x in ranks if x>20)}")

    print("\n=== CHUNK SHAPE ===")
    if gold_sizes:
        gold_sizes.sort()
        print(f"  gold chunk chars: median {gold_sizes[len(gold_sizes)//2]}  "
              f"min {gold_sizes[0]}  max {gold_sizes[-1]}")
    print(f"  gold spans straddling >1 chunk: {span_straddle}")
    if contract_sizes:
        contract_sizes.sort()
        print(f"  chunks per contract: median {contract_sizes[len(contract_sizes)//2]}")

    worst = Counter(r["category"] for r in rows if not r["verdict"].startswith("OK"))
    print("\n=== CATEGORIES THAT MISS MOST ===")
    for cat, c in worst.most_common(8):
        print(f"  {c}x  {cat}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"tally": dict(tally), "rows": rows}, f, indent=2)
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate ClauseRAG on the golden set.

Retrieval metrics (deterministic, vs CUAD gold chunks — NO LLM judge):
    context precision@k, rank-aware context precision, context recall@k,
    hit@k, MRR, nDCG@k

Generation metrics (only with --llm; still deterministic — NO LLM judge):
    faithfulness  = citations valid AND supporting quote is an exact substring
                    of the supplied evidence (i.e. verifiably grounded)
    citation precision = cited chunks that are actually gold
    answer F1 / answer recall vs the gold answer span (SQuAD-style)
    refusal accuracy on negatives (must answer 'not_found')

Usage:
    python -m clause_rag.cli.evaluate
    python -m clause_rag.cli.evaluate --no-rerank
    python -m clause_rag.cli.evaluate --llm
"""
import argparse
import json

from tqdm import tqdm

from clause_rag.config import settings
from clause_rag.eval.metrics import (
    answer_recall,
    context_precision,
    context_precision_rank_aware,
    context_recall,
    hit_at_k,
    mean,
    ndcg_at_k,
    precision_ceiling,
    reciprocal_rank,
    span_containment,
    token_f1,
)
from clause_rag.ingest.chunker import ClauseChunker
from clause_rag.ingest.loader import load_contracts
from clause_rag.ingest.metadata import gold_chunk_ids
from clause_rag.ingest.normalize import normalize
from clause_rag.retrieve.pipeline import HybridRetriever


def load_golden(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ClauseRAG on the golden set")
    ap.add_argument("--golden", default=str(settings.GOLDEN_PATH))
    ap.add_argument("--k-values", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--retrieve-k", type=int, default=10)
    ap.add_argument("--cross-k", type=int, default=10)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--llm", action="store_true", help="also run generation metrics")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None, help="write metrics JSON here")
    args = ap.parse_args()

    golden = load_golden(args.golden)
    if args.limit:
        golden = golden[:args.limit]

    contracts = {c.contract_id: c for c in load_contracts()}
    chunker = ClauseChunker()
    cache = {}

    def chunks_for(cid):
        if cid not in cache:
            c = contracts[cid]
            cache[cid] = chunker.chunk(normalize(c.text), c.contract_id, c.name)
        return cache[cid]

    retriever = HybridRetriever(use_reranker=not args.no_rerank)
    gen = None
    if args.llm:
        from clause_rag.generate.generator import Generator
        gen = Generator()

    # accumulators
    r = {f"cp@{k}": [] for k in args.k_values}
    r.update({f"cr@{k}": [] for k in args.k_values})
    r.update({f"hit@{k}": [] for k in args.k_values})
    r.update({f"ndcg@{k}": [] for k in args.k_values})
    r["cp_rank_aware"] = []
    r["mrr"] = []
    r.update({f"ceil@{k}": [] for k in args.k_values})
    cross_prec, cross_found = [], []
    faith, cite_prec, ans_f1, ans_rec, answered_rate = [], [], [], [], []
    refusal = []
    parse_ok, cites_ok, quote_ok, salvaged, repaired = [], [], [], [], []
    span_hit = []

    for item in tqdm(golden, desc="Evaluating"):
        scope, expected = item["scope"], item["expected"]

        if scope == "single" and expected == "answered":
            cid, cat = item["contract_id"], item["category"]
            chunks = chunks_for(cid)
            anns = [a for a in contracts[cid].annotations if a.category == cat]
            gold = gold_chunk_ids(chunks, anns)
            if not gold:
                continue
            results = retriever.retrieve(item["question"], contract_id=cid,
                                         top_k=args.retrieve_k)
            ids = [c.chunk_id for c in results]
            for k in args.k_values:
                r[f"cp@{k}"].append(context_precision(ids, gold, k))
                r[f"cr@{k}"].append(context_recall(ids, gold, k))
                r[f"hit@{k}"].append(hit_at_k(ids, gold, k))
                r[f"ndcg@{k}"].append(ndcg_at_k(ids, gold, k))
                r[f"ceil@{k}"].append(precision_ceiling(gold, k))
            r["cp_rank_aware"].append(
                context_precision_rank_aware(ids, gold, args.retrieve_k))
            r["mrr"].append(reciprocal_rank(ids, gold))

            if gen:
                evidence = results[:settings.TOP_K_RERANK]
                ans = gen.generate(item["question"], evidence)
                d = gen.last_diagnostics
                parse_ok.append(1.0 if d.get("parse_ok") else 0.0)
                cites_ok.append(1.0 if d.get("cites_ok") else 0.0)
                quote_ok.append(1.0 if d.get("quote_ok") else 0.0)
                salvaged.append(1.0 if d.get("salvaged") else 0.0)
                repaired.append(1.0 if d.get("repaired") else 0.0)

                ev_ids = {c.chunk_id for c in evidence}
                cited = set(ans.cited_chunk_ids)
                q_ok = True
                if ans.supporting_quote:
                    q = " ".join(ans.supporting_quote.split())
                    q_ok = any(q in " ".join(c.text.split()) for c in evidence)
                # Faithfulness = "does an ASSERTED answer stay grounded?".
                # A refusal asserts nothing, so it cannot be unfaithful; it is a
                # recall miss and is excluded here (tracked by answered_rate).
                if ans.status == "answered":
                    grounded = bool(cited) and cited.issubset(ev_ids) and q_ok
                    faith.append(1.0 if grounded else 0.0)
                if cited:
                    cite_prec.append(len(cited & gold) / len(cited))
                answered_rate.append(1.0 if ans.status == "answered" else 0.0)
                gold_spans = [a["text"] for ann in anns for a in ann.answers
                              if a.get("text")]
                gold_text = " ".join(gold_spans)
                ans_f1.append(token_f1(ans.answer, gold_text))
                ans_rec.append(answer_recall(ans.answer, gold_text))
                span_hit.append(span_containment(ans.answer, gold_spans))

        elif scope == "cross":
            gold_contracts = set(item["gold_contract_ids"])
            results = retriever.retrieve(item["question"], top_k=args.cross_k)
            hits = [c.contract_id for c in results]
            if hits:
                cross_prec.append(sum(1 for h in hits if h in gold_contracts) / len(hits))
            cross_found.append(len({h for h in hits if h in gold_contracts}))

        elif scope == "single" and expected == "not_found":
            if not gen:
                continue
            results = retriever.retrieve(item["question"],
                                         contract_id=item["contract_id"],
                                         top_k=args.retrieve_k)
            ans = gen.generate(item["question"], results[:settings.TOP_K_RERANK])
            refusal.append(1.0 if ans.status == "not_found" else 0.0)

    mode = "fusion-only (no rerank)" if args.no_rerank else "fusion + BGE rerank"
    n_single = len(r["mrr"])

    out = {"mode": mode, "n_single_answered": n_single, "n_cross": len(cross_prec)}
    print("\n" + "=" * 66)
    print(f"CLAUSERAG GOLDEN EVAL   [{mode}]")
    print("=" * 66)

    print(f"\n── RETRIEVAL (single-contract, n={n_single}) "
          "— deterministic vs CUAD gold spans")
    print(f"  {'k':<4}{'CtxPrec':>9}{'(ceiling)':>11}{'%ofMax':>9}"
          f"{'CtxRecall':>11}{'hit@k':>8}{'nDCG':>8}")
    for k in args.k_values:
        cp, cr = mean(r[f"cp@{k}"]), mean(r[f"cr@{k}"])
        hk, nd = mean(r[f"hit@{k}"]), mean(r[f"ndcg@{k}"])
        ceil = mean(r[f"ceil@{k}"])
        pct = (cp / ceil) if ceil else 0.0
        out[f"context_precision@{k}"] = cp
        out[f"context_precision_ceiling@{k}"] = ceil
        out[f"context_precision_pct_of_max@{k}"] = pct
        out[f"context_recall@{k}"] = cr
        out[f"hit@{k}"] = hk
        out[f"ndcg@{k}"] = nd
        print(f"  {k:<4}{cp:>9.4f}{ceil:>11.4f}{pct:>9.1%}"
              f"{cr:>11.4f}{hk:>8.4f}{nd:>8.4f}")
    out["context_precision_rank_aware"] = mean(r["cp_rank_aware"])
    out["mrr"] = mean(r["mrr"])
    print(f"\n  Rank-aware Context Precision (RAGAS-style): "
          f"{out['context_precision_rank_aware']:.4f}")
    print(f"  MRR                                       : {out['mrr']:.4f}")

    if cross_prec:
        out["cross_precision@k"] = mean(cross_prec)
        out["cross_gold_contracts_found"] = mean(cross_found)
        print(f"\n── CROSS-CONTRACT (n={len(cross_prec)}, top-{args.cross_k})")
        print(f"  precision@{args.cross_k} (by contract) : {out['cross_precision@k']:.4f}")
        print(f"  avg gold contracts in top-{args.cross_k}: "
              f"{out['cross_gold_contracts_found']:.2f}")

    if gen:
        out["faithfulness"] = mean(faith)
        out["parse_success"] = mean(parse_ok)
        out["citations_valid_rate"] = mean(cites_ok)
        out["quote_verbatim_rate"] = mean(quote_ok)
        out["salvaged_rate"] = mean(salvaged)
        out["repair_rate"] = mean(repaired)
        out["citation_precision"] = mean(cite_prec)
        out["answer_span_hit"] = mean(span_hit)
        out["answer_f1"] = mean(ans_f1)
        out["answer_recall"] = mean(ans_rec)
        out["answered_rate"] = mean(answered_rate)
        out["refusal_accuracy"] = mean(refusal)
        print(f"\n── GENERATION (n={len(faith)}) — deterministic, NO LLM judge")
        print(f"  Faithfulness (grounded)   : {out['faithfulness']:.4f}")
        print("    ├─ parse success        : "
              f"{out['parse_success']:.4f}   (valid JSON/schema)")
        print("    ├─ citations valid      : "
              f"{out['citations_valid_rate']:.4f}")
        print("    └─ quote verbatim       : "
              f"{out['quote_verbatim_rate']:.4f}")
        print(f"  Repair-retry rate         : {out['repair_rate']:.4f}")
        print(f"  Salvaged (quote dropped)  : {out['salvaged_rate']:.4f}")
        print(f"  Citation precision        : {out['citation_precision']:.4f}")
        print("  Answer span-hit (primary) : "
              f"{out['answer_span_hit']:.4f}   <- replaces token-F1")
        print(f"  Answer F1 (legacy)        : {out['answer_f1']:.4f}")
        print(f"  Answered rate             : {out['answered_rate']:.4f}")
        print(f"\n── NEGATIVES / REFUSAL (n={len(refusal)})")
        print(f"  Correct 'not_found'       : {out['refusal_accuracy']:.4f}")
    else:
        print("\n(generation + refusal metrics skipped; pass --llm to include)")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nMetrics written to {args.out}")


if __name__ == "__main__":
    main()

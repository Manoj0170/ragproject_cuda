#!/usr/bin/env python3
"""Query the ClauseRAG pipeline.

Usage:
    python -m clause_rag.cli.ask -q "What is the governing law?" --contract Franchise
    python -m clause_rag.cli.ask -q "Any non-compete?" --no-llm
"""
import argparse

from clause_rag.config import settings
from clause_rag.ingest.loader import load_contracts
from clause_rag.retrieve.pipeline import HybridRetriever


def resolve_contract_id(substring: str) -> str:
    s = substring.lower()
    for c in load_contracts():
        if s in c.name.lower() or substring == c.contract_id:
            return c.contract_id
    raise SystemExit(f"No contract matches: {substring!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask ClauseRAG a question")
    ap.add_argument("-q", "--question", required=True)
    ap.add_argument("--contract", default=None)
    ap.add_argument("--category", default=None)
    ap.add_argument("--top-k", type=int, default=settings.TOP_K_RERANK)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    contract_id = resolve_contract_id(args.contract) if args.contract else None
    categories = [args.category] if args.category else None

    retriever = HybridRetriever(use_reranker=not args.no_rerank)
    evidence = retriever.retrieve(args.question, contract_id=contract_id,
                                  categories=categories, top_k=args.top_k)

    print(f"\nQ: {args.question}")
    if contract_id:
        print(f"   (contract: {contract_id})")
    print(f"\nTop {len(evidence)} evidence chunks:")
    for i, c in enumerate(evidence, 1):
        rr = f"{c.rerank_score:.3f}" if c.rerank_score is not None else "n/a"
        print(f"  {i}. [{c.chunk_id}] rerank={rr}  {c.contract_name[:40]}")
        print(f"     {c.text[:160].strip()}...")

    if args.no_llm:
        return

    from clause_rag.generate.generator import Generator
    from clause_rag.generate.validate import scorecard

    print("\nGenerating answer...")
    answer = Generator().generate(args.question, evidence, category_hint=args.category)
    print("\n" + "=" * 60)
    print(f"STATUS: {answer.status}   STRENGTH: {answer.evidence_strength}")
    print(f"\nANSWER:\n{answer.answer}")
    if answer.supporting_quote:
        print(f'\nQUOTE: "{answer.supporting_quote}"')
    if answer.cited_chunk_ids:
        print(f"\nCITATIONS: {', '.join(answer.cited_chunk_ids)}")
    print(f"\nSCORECARD: {scorecard(answer, evidence)}")


if __name__ == "__main__":
    main()

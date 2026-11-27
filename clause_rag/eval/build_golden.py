#!/usr/bin/env python3
"""Build the golden evaluation set from CUAD by rewriting phrasing only.

  - questions: category-level natural rewrites (question_templates.py)
  - gold     : CUAD's lawyer-annotated spans, reused as-is
  - answered : (contract, category) pairs where the clause EXISTS
  - negatives: (contract, category) pairs where it does NOT (refusal test)
  - cross    : corpus-wide, gold = every contract containing that clause

Deterministic given --seed.

Usage:
    python -m clause_rag.eval.build_golden --single 45 --negatives 12 --cross 15
"""
import argparse
import json
import random
from collections import defaultdict

from clause_rag.config import settings
from clause_rag.eval.question_templates import CROSS_TEMPLATES, SINGLE_TEMPLATES
from clause_rag.ingest.loader import load_contracts


def main() -> None:
    ap = argparse.ArgumentParser(description="Build golden eval set from CUAD")
    ap.add_argument("--single", type=int, default=45)
    ap.add_argument("--negatives", type=int, default=12)
    ap.add_argument("--cross", type=int, default=15)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--seed", type=int, default=settings.RANDOM_SEED)
    ap.add_argument("--out", default=str(settings.GOLDEN_PATH))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    contracts = load_contracts()
    by_id = {c.contract_id: c for c in contracts}

    has_cat = defaultdict(set)
    lacks_cat = defaultdict(set)
    for c in contracts:
        answerable = {a.category for a in c.annotations if a.answers}
        for cat in SINGLE_TEMPLATES:
            (has_cat[cat] if cat in answerable else lacks_cat[cat]).add(c.contract_id)

    eligible = set(args.splits)
    items = []

    cats = list(SINGLE_TEMPLATES)
    rng.shuffle(cats)
    per_cat = max(1, args.single // len(cats) + 1)
    n = 0
    for cat in cats:
        pool = [cid for cid in has_cat[cat] if by_id[cid].split in eligible]
        rng.shuffle(pool)
        for cid in pool[:per_cat]:
            if n >= args.single:
                break
            items.append({"id": f"single_{n:03d}", "scope": "single",
                          "expected": "answered",
                          "question": SINGLE_TEMPLATES[cat],
                          "contract_id": cid, "category": cat})
            n += 1
        if n >= args.single:
            break

    neg_cats = list(SINGLE_TEMPLATES)
    rng.shuffle(neg_cats)
    n = 0
    for cat in neg_cats:
        pool = [cid for cid in lacks_cat[cat] if by_id[cid].split in eligible]
        rng.shuffle(pool)
        for cid in pool[:1]:
            if n >= args.negatives:
                break
            items.append({"id": f"neg_{n:03d}", "scope": "single",
                          "expected": "not_found",
                          "question": SINGLE_TEMPLATES[cat],
                          "contract_id": cid, "category": cat})
            n += 1
        if n >= args.negatives:
            break

    cross_cats = list(CROSS_TEMPLATES)
    rng.shuffle(cross_cats)
    for i, cat in enumerate(cross_cats[:args.cross]):
        gold = sorted(has_cat[cat])
        items.append({"id": f"cross_{i:03d}", "scope": "cross",
                      "expected": "answered", "question": CROSS_TEMPLATES[cat],
                      "category": cat, "gold_contract_ids": gold,
                      "gold_contract_count": len(gold)})

    settings.ensure_dirs()
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it) + "\n" for it in items)

    n_single = sum(1 for i in items if i["scope"] == "single" and i["expected"] == "answered")
    n_neg = sum(1 for i in items if i["expected"] == "not_found")
    n_cross = sum(1 for i in items if i["scope"] == "cross")
    print(f"Golden set written to {args.out}")
    print(f"  single answered : {n_single}")
    print(f"  single negatives: {n_neg}")
    print(f"  cross-contract  : {n_cross}")
    print(f"  TOTAL           : {len(items)}")


if __name__ == "__main__":
    main()

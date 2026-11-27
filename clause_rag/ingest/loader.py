"""Load CUAD contracts from the SQuAD-format CUAD_v1.json."""
import hashlib
import json
import re

from clause_rag.config import settings
from clause_rag.schemas import Annotation, Contract

_CATEGORY_RE = re.compile(r'related to "([^"]+)"')


def _slug(name: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_")[:60]
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"{base}_{digest}" if base else digest


def _extract_category(question: str) -> str:
    m = _CATEGORY_RE.search(question)
    if m:
        return m.group(1).strip()
    alt = re.search(r'"([^"]+)"', question)
    return alt.group(1).strip() if alt else ""


def _assign_split(contract_id: str) -> str:
    bucket = int(hashlib.sha1(contract_id.encode("utf-8")).hexdigest(), 16) % 10
    return "train" if bucket < 8 else ("dev" if bucket == 8 else "test")


def load_contracts(cuad_json: str | None = None,
                   limit: int | None = None) -> list[Contract]:
    path = cuad_json or settings.CUAD_JSON
    limit = settings.CONTRACT_LIMIT if limit is None else limit

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)["data"]

    contracts: list[Contract] = []
    for entry in data[:limit]:
        name = entry["title"]
        para = entry["paragraphs"][0]
        cid = _slug(name)
        anns = [
            Annotation(
                id=qa["id"],
                question=qa["question"],
                category=_extract_category(qa["question"]),
                answers=qa.get("answers", []),
                is_impossible=qa.get("is_impossible", False),
            )
            for qa in para.get("qas", [])
        ]
        contracts.append(Contract(
            contract_id=cid, name=name, text=para["context"],
            split=_assign_split(cid), annotations=anns,
        ))
    return contracts

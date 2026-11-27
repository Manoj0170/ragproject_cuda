"""Load CUAD contracts (SQuAD format) into annotation-free ContractDocuments."""
from __future__ import annotations

import re
from pathlib import Path

from src.data.normalizer import NormalizationResult, TextNormalizer
from src.data.schemas import ContractDocument
from src.utils.hashing import sha1_short
from src.utils.io import read_json

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_COMPANY_RE = re.compile(r"^(.+?)_(?=\d)")
# Exhibit tokens such as "-EX-10.24-", "_EX-10.1_", "_EX1A-6 MAT CTRCT_".
_EXHIBIT_RE = re.compile(r"(?<=[-_])EX(?:1A)?-")
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
# Exhibit sub-number left in front of the agreement, e.g. "EX-10.2-10-ENDORSEMENT AGREEMENT".
_LEADING_EXHIBIT_NUM_RE = re.compile(r"^\d[\d.]*-\s*")


def make_document_id(title: str) -> str:
    """Deterministic, unique slug: `<lowercase alnum slug (<= 80 chars)>_<sha1[:8]>`."""
    slug = _SLUG_RE.sub("_", title.lower()).strip("_")[:80].strip("_")
    digest = sha1_short(title, 8)
    return f"{slug}_{digest}" if slug else digest


def _title_case(text: str) -> str:
    """Title-case all-upper / all-lower words; keep mixed-case words (e.g. "50MWp")."""
    words = []
    for word in text.split():
        if word.isupper() or word.islower():
            word = _WORD_RE.sub(lambda m: m.group(0).capitalize(), word)
        words.append(word)
    return " ".join(words)


def make_display_name(title: str) -> str:
    """Humanized contract name derived only from the CUAD title (filename).

    "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT" -> "LIMEENERGYCO Distributor Agreement".
    company = text before the first "_" followed by a digit ("_" -> " ", since filenames use
    "_" for "&" / "'"); agreement = text after the last exhibit token minus any leftover
    exhibit sub-number (title-cased). An empty agreement yields just the company. Falls back
    to the title with "_" -> " ".
    """
    def humanize(text: str) -> str:
        return " ".join(text.replace("_", " ").split())

    fallback = humanize(title)
    company = _COMPANY_RE.match(title)
    if not company:
        return fallback
    exhibits = list(_EXHIBIT_RE.finditer(title, company.end()))
    if not exhibits:
        return fallback
    last = exhibits[-1]
    separator = title[last.start() - 1]          # "-" or "_" closes the exhibit token too
    _, found, agreement = title[last.end():].partition(separator)
    if not found:
        return fallback
    name = humanize(company.group(1))
    agreement = humanize(_LEADING_EXHIBIT_NUM_RE.sub("", agreement.lstrip(" _")))
    return f"{name} {_title_case(agreement)}" if agreement else name


def load_cuad_json(path: str | Path) -> list[dict]:
    """Raw SQuAD `data` entries of CUAD_v1.json."""
    return read_json(path)["data"]


def contracts_from_entries(
    entries: list[dict], normalizer: TextNormalizer, limit: int | None = None,
) -> tuple[list[ContractDocument], dict[str, NormalizationResult]]:
    """Build documents plus their normalization results keyed by title (normalizes once).

    Only `title` and `paragraphs[0].context` are read: documents carry NO annotations.
    """
    docs: list[ContractDocument] = []
    results: dict[str, NormalizationResult] = {}
    for entry in entries[:limit]:
        title = entry["title"]
        if title in results:
            raise ValueError(f"duplicate CUAD title: {title!r}")
        raw_text = entry["paragraphs"][0]["context"]
        result = normalizer.normalize(raw_text)
        results[title] = result
        docs.append(ContractDocument(
            document_id=make_document_id(title),
            title=title,
            display_name=make_display_name(title),
            raw_text=raw_text,
            normalized_text=result.text,
            metadata={"source": "CUAD", "raw_chars": len(raw_text),
                      "normalized_chars": len(result.text)},
        ))
    return docs, results


def load_contracts(path: str | Path, normalizer: TextNormalizer,
                   limit: int | None = None) -> list[ContractDocument]:
    """Load and normalize the first `limit` contracts (all when None)."""
    return contracts_from_entries(load_cuad_json(path), normalizer, limit)[0]

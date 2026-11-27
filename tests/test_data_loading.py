"""CUAD loading: ids, display names, contracts, annotations, splits, real-data smoke tests."""
from __future__ import annotations

import collections
import hashlib
import json
import logging
import re
from pathlib import Path

import pytest

from src.data.annotation_loader import extract_category, load_annotations
from src.data.cuad_loader import (
    contracts_from_entries,
    load_contracts,
    load_cuad_json,
    make_display_name,
    make_document_id,
)
from src.data.normalizer import TextNormalizer
from src.data.splits import assign_splits, load_official_split
from src.evaluation.question_templates import NATURAL_QUESTIONS
from src.utils.io import write_json

ROOT = Path(__file__).resolve().parent.parent
CUAD_JSON = ROOT / "data" / "raw" / "CUAD_v1" / "CUAD_v1.json"
SPLIT_DIR = ROOT / "data" / "raw" / "annotations"
needs_cuad = pytest.mark.skipif(not CUAD_JSON.exists(), reason="CUAD_v1.json not on disk")
needs_split = pytest.mark.skipif(not (SPLIT_DIR / "test.json").exists(),
                                 reason="official CUAD split files not on disk")


def question(category: str) -> str:
    return (f'Highlight the parts (if any) of this contract related to "{category}" that '
            f"should be reviewed by a lawyer. Details: something")


def entry(title: str, context: str, qas: list[dict]) -> dict:
    return {"title": title, "paragraphs": [{"context": context, "qas": qas}]}


# --------------------------------------------------------------------------- #
# ids and display names
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("title, expected", [
    ("LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT", "LIMEENERGYCO Distributor Agreement"),
    ("SoupmanInc_20150814_8-K_EX-10.1_9230148_EX-10.1_Franchise Agreement1",
     "SoupmanInc Franchise Agreement1"),
    ("ENERGOUSCORP_03_16_2017-EX-10.24-STRATEGIC ALLIANCE AGREEMENT",
     "ENERGOUSCORP Strategic Alliance Agreement"),
    ("TALCOTTRESOLUTIONLIFEINSURANCECO-SEPARATEACCOUNTTWELVE_04_30_2020-EX-99.8(L)-SERVICE "
     "AGREEMENT", "TALCOTTRESOLUTIONLIFEINSURANCECO-SEPARATEACCOUNTTWELVE Service Agreement"),
    # "_" inside the company stands for "&" / "'" in the filename -> space
    ("GIGGLESN_HUGS,INC_06_23_2016-EX-10.2-STRATEGIC ALLIANCE AGREEMENT",
     "GIGGLESN HUGS,INC Strategic Alliance Agreement"),
    ("MACY_S,INC_05_11_2020-EX-99.4-JOINT FILING AGREEMENT", "MACY S,INC Joint Filing Agreement"),
    ("MOELIS_CO_03_24_2014-EX-10.19-STRATEGIC ALLIANCE AGREEMENT",
     "MOELIS CO Strategic Alliance Agreement"),
    # leftover exhibit sub-number is dropped; an empty agreement part yields just the company
    ("SPORTHALEYINC_09_29_1997-EX-10.2-10-ENDORSEMENT AGREEMENT",
     "SPORTHALEYINC Endorsement Agreement"),
    ("MSCIINC_02_28_2008-EX-10.10-", "MSCIINC"),
    ("CcRealEstateIncomeFundadv_20181205_POS 8C_EX-99.(H)(3)_11447739_EX-99.(H)(3)_Marketing "
     "Agreement", "CcRealEstateIncomeFundadv Marketing Agreement"),
    ("IntegrityFunds_20200121_485BPOS_EX-99.E UNDR CONTR_11948727_EX-99.E UNDR CONTR_Service "
     "Agreement", "IntegrityFunds Service Agreement"),
    ("SOLUTIONSVENDINGINTERNATIONAL,INC_03_31_2020-EX1A-1 UNDR AGMT-SERVICES AGREEMENT",
     "SOLUTIONSVENDINGINTERNATIONAL,INC Services Agreement"),
    ("FEDERATEDGOVERNMENTINCOMESECURITIESINC_04_28_2020-EX-99.SERV AGREE-SERVICES "
     "AGREEMENT_SECONDAMENDMENT",
     "FEDERATEDGOVERNMENTINCOMESECURITIESINC Services Agreement Secondamendment"),
    ("UpjohnInc_20200121_10-12G_EX-2.6_11948692_EX-2.6_Manufacturing Agreement_ Supply Agreement",
     "UpjohnInc Manufacturing Agreement Supply Agreement"),
    ("BIOAMBERINC_04_10_2013-EX-10.34-DEVELOPMENT AGREEMENT (1)",
     "BIOAMBERINC Development Agreement (1)"),
    ("NETGEAR,INC_04_21_2003-EX-10.16- AMENDMENT #2 TO THE DISTRIBUTION AGREEMENT",
     "NETGEAR,INC Amendment #2 To The Distribution Agreement"),
    # fallbacks: no "_<digit>" company prefix / no exhibit token
    ("HEMISPHERX - Sales, Marketing, Distribution, and Supply Agreement",
     "HEMISPHERX - Sales, Marketing, Distribution, and Supply Agreement"),
    ("Monsanto Company - SECOND A_R EXCLUSIVE AGENCY AND MARKETING AGREEMENT ",
     "Monsanto Company - SECOND A R EXCLUSIVE AGENCY AND MARKETING AGREEMENT"),
    ("Foo_2020_no exhibit here", "Foo 2020 no exhibit here"),
])
def test_make_display_name(title, expected):
    assert make_display_name(title) == expected
    assert make_display_name(title) == make_display_name(title)


def test_make_document_id_format_and_uniqueness():
    title = "LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT"
    doc_id = make_document_id(title)
    # pinned: ids must be identical across processes (sha1, never Python's salted hash())
    assert doc_id == "limeenergyco_09_09_1999_ex_10_distributor_agreement_382493e4"
    # identical slugs still get distinct ids thanks to the title hash
    assert make_document_id("A-B  C") != make_document_id("a_b_c")
    long_id = make_document_id("X" * 300 + " !!! " + "Y" * 10)
    assert len(long_id) <= 80 + 9 and "__" not in long_id
    assert make_document_id("!!!") == "9a7b006d"


# --------------------------------------------------------------------------- #
# contracts + annotations on synthetic CUAD-format data
# --------------------------------------------------------------------------- #

PAD = "Lorem ipsum dolor sit amet. " * 30          # > 500 chars


def synthetic_entries() -> list[dict]:
    ctx = ("EXHIBIT 10.1\r\n\r\n\r\n\r\n   DISTRIBUTOR  AGREEMENT\r\n\r\n"
           "This Agreement shall be governed by the laws of  the State of\tDelaware.   \r\n"
           + PAD + "The term is five (5) years." + PAD + "END")
    governing = "governed by the laws of  the State of\tDelaware."
    term = "The term is five (5) years."
    qas = [
        {"id": "C1__Governing Law", "question": question("Governing Law"), "is_impossible": False,
         "answers": [{"text": governing, "answer_start": ctx.index(governing)},
                     {"text": governing, "answer_start": ctx.index(governing) + 3}]},
        {"id": "C1__Expiration Date", "question": question("Expiration Date"),
         "is_impossible": False,
         "answers": [{"text": term, "answer_start": 5},                       # far off -> global
                     {"text": "not in this contract", "answer_start": 10}]},  # unalignable
        {"id": "C1__Audit Rights", "question": question("Audit Rights"), "is_impossible": True,
         "answers": []},
    ]
    other = entry("OTHERCO_01_01_2001-EX-10-SUPPLY AGREEMENT", "Supply terms here.", [])
    return [entry("ACME_01_02_2003-EX-10.1-DISTRIBUTOR AGREEMENT", ctx, qas), other]


def test_load_contracts_has_no_annotations(tmp_path):
    path = write_json(tmp_path / "cuad.json", {"version": "test", "data": synthetic_entries()})
    normalizer = TextNormalizer()
    docs = load_contracts(path, normalizer)
    assert [d.display_name for d in docs] == ["ACME Distributor Agreement",
                                              "OTHERCO Supply Agreement"]
    doc = docs[0]
    assert doc.raw_text == synthetic_entries()[0]["paragraphs"][0]["context"]
    assert doc.normalized_text == normalizer.normalize(doc.raw_text).text
    assert doc.normalized_text.startswith("EXHIBIT 10.1\n\n DISTRIBUTOR AGREEMENT\n\nThis")
    assert doc.document_id == make_document_id(doc.title)
    serialized = json.dumps(doc.model_dump())
    for leaked in ("Governing Law", "qas", "answer", "is_impossible", "C1__"):
        assert leaked not in serialized
    assert set(doc.metadata) == {"source", "raw_chars", "normalized_chars"}
    assert len(load_contracts(path, normalizer, limit=1)) == 1


def test_contracts_from_entries_rejects_duplicate_titles():
    e = synthetic_entries()[1]
    with pytest.raises(ValueError, match="duplicate"):
        contracts_from_entries([e, e], TextNormalizer())


def test_load_annotations_alignment_and_mapping():
    entries = synthetic_entries()
    docs, results = contracts_from_entries(entries, TextNormalizer())
    records = load_annotations(entries, {d.title: d for d in docs}, results)
    by_id = {r.annotation_id: r for r in records}
    assert sorted(by_id) == ["C1__Expiration Date__0", "C1__Expiration Date__1",
                             "C1__Governing Law__0", "C1__Governing Law__1"]
    doc = docs[0]

    exact = by_id["C1__Governing Law__0"]
    assert exact.alignment_ok and exact.alignment_note is None
    assert exact.category == "Governing Law" and exact.document_id == doc.document_id
    assert doc.raw_text[exact.original_start:exact.original_end] == exact.answer_text
    assert exact.normalized_answer_text == "governed by the laws of the State of Delaware."
    assert doc.normalized_text[exact.normalized_start:exact.normalized_end] == \
        exact.normalized_answer_text

    local = by_id["C1__Governing Law__1"]
    assert local.alignment_ok and local.alignment_note.startswith("realigned:")
    assert "local" in local.alignment_note
    assert local.original_start == exact.original_start
    assert local.answer_text == exact.answer_text               # never rewritten

    far = by_id["C1__Expiration Date__0"]
    assert far.alignment_ok and "global" in far.alignment_note
    assert far.normalized_answer_text == "The term is five (5) years."

    missing = by_id["C1__Expiration Date__1"]
    assert not missing.alignment_ok and missing.alignment_note.startswith("unaligned")
    assert (missing.original_start, missing.original_end) == (10, 10 + len(missing.answer_text))
    assert missing.normalized_start <= missing.normalized_end


def test_load_annotations_skips_unloaded_documents_and_checks_consistency():
    entries = synthetic_entries()
    docs, results = contracts_from_entries(entries, TextNormalizer(), limit=1)
    assert load_annotations(entries[1:], {d.title: d for d in docs}, results) == []
    other_docs, other_results = contracts_from_entries(entries[1:], TextNormalizer())
    mismatched = {docs[0].title: other_results[other_docs[0].title]}
    with pytest.raises(ValueError, match="mismatch"):
        load_annotations(entries, {d.title: d for d in docs}, mismatched)


def test_extract_category():
    assert extract_category(question("Rofr/Rofo/Rofn")) == "Rofr/Rofo/Rofn"
    assert extract_category('related to "A" and related to "B"') == "A"
    assert extract_category("no category here") == ""


# --------------------------------------------------------------------------- #
# splits
# --------------------------------------------------------------------------- #

TRAIN = [f"TRAIN_CO_{i:03d}-EX-10-AGREEMENT" for i in range(100)]
TEST = [f"TEST_CO_{i:03d}-EX-10-AGREEMENT" for i in range(25)]


def test_load_official_split_from_squad_json(tmp_path):
    write_json(tmp_path / "train_separate_questions.json",
               {"data": [entry(t, "x", []) for t in TRAIN]})
    write_json(tmp_path / "nested" / "test.json", {"data": [entry(t, "x", []) for t in TEST]})
    write_json(tmp_path / "CUAD_v1.json", {"data": [entry("IGNORED", "x", [])]})
    assert load_official_split(tmp_path) == {"train": set(TRAIN), "test": set(TEST)}


def test_load_official_split_from_txt(tmp_path):
    (tmp_path / "train_titles.txt").write_text("\n".join(TRAIN) + "\n\n", encoding="utf-8")
    (tmp_path / "test_titles.txt").write_text("\r\n".join(TEST), encoding="utf-8")
    assert load_official_split(tmp_path) == {"train": set(TRAIN), "test": set(TEST)}


def test_load_official_split_ignores_unrelated_and_archive_files(tmp_path):
    write_json(tmp_path / "train_separate_questions.json",
               {"data": [entry(t, "x", []) for t in TRAIN]})
    write_json(tmp_path / "test.json", {"data": [entry(t, "x", []) for t in TEST]})
    for junk in ("latest_download_notes.txt", "attestation.txt", "contest.json",
                 "testing.txt", "train_test_split.txt"):
        (tmp_path / junk).write_text("downloaded data.zip\nsha256 abc\n", encoding="utf-8")
    apple_double = b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X"
    (tmp_path / "__MACOSX").mkdir()
    (tmp_path / "__MACOSX" / "._test.json").write_bytes(apple_double)
    (tmp_path / "._train_separate_questions.json").write_bytes(apple_double)
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache" / "test.txt").write_text("STALE", encoding="utf-8")
    assert load_official_split(tmp_path) == {"train": set(TRAIN), "test": set(TEST)}


def test_load_official_split_names_non_squad_file(tmp_path):
    (tmp_path / "train.txt").write_text("A", encoding="utf-8")
    write_json(tmp_path / "test_config.json", {"model": "x"})
    with pytest.raises(ValueError, match="test_config.json.*data\\[\\].title"):
        load_official_split(tmp_path)


def test_load_official_split_missing_or_invalid(tmp_path):
    assert load_official_split(tmp_path) == {}
    assert load_official_split(tmp_path / "does_not_exist") == {}
    (tmp_path / "notes.txt").write_text("TRAIN_CO_000", encoding="utf-8")
    assert load_official_split(tmp_path) == {}
    (tmp_path / "train.txt").write_text("A\nB", encoding="utf-8")
    with pytest.raises(ValueError, match="both"):
        load_official_split(tmp_path)
    (tmp_path / "test.txt").write_text("B", encoding="utf-8")
    with pytest.raises(ValueError, match="both official train and test"):
        load_official_split(tmp_path)


def test_assign_splits_with_official_split():
    official = {"train": set(TRAIN), "test": set(TEST)}
    titles = TRAIN + TEST
    splits = assign_splits(titles, official, dev_fraction=0.15, seed=42)
    assert splits == assign_splits(list(reversed(titles)), official, 0.15, 42)
    counts = collections.Counter(splits.values())
    assert counts == {"train": 85, "dev": 15, "test": 25}
    assert {t for t, s in splits.items() if s == "test"} == set(TEST)
    assert {t for t, s in splits.items() if s == "dev"} <= set(TRAIN)
    # assignment of a title does not depend on which other titles are loaded (limit)
    subset = TRAIN[:10] + TEST[:3]
    assert assign_splits(subset, official, 0.15, 42) == {t: splits[t] for t in subset}
    other_seed = assign_splits(titles, official, 0.15, 7)
    assert {t for t, s in other_seed.items() if s == "dev"} != \
        {t for t, s in splits.items() if s == "dev"}
    with pytest.raises(ValueError, match="absent"):
        assign_splits(titles + ["UNKNOWN"], official, 0.15, 42)


def test_assign_splits_official_dev_sample_is_pinned():
    # pinned across processes: the seeded sample must not depend on set iteration order
    shuffled = {"train": set(reversed(TRAIN)), "test": set(TEST)}
    splits = assign_splits(TRAIN + TEST, shuffled, dev_fraction=0.15, seed=42)
    dev = sorted(t for t, s in splits.items() if s == "dev")
    assert dev == [f"TRAIN_CO_{i:03d}-EX-10-AGREEMENT"
                   for i in (3, 4, 11, 13, 14, 17, 28, 31, 35, 54, 69, 75, 81, 86, 94)]


def test_assign_splits_warns_when_subset_has_few_dev_titles(caplog):
    official = {"train": set(TRAIN), "test": set(TEST)}
    with caplog.at_level(logging.WARNING, logger="src.data.splits"):
        full = assign_splits(TRAIN + TEST, official, 0.15, 42)
    assert not caplog.records
    subset = [t for t in TRAIN if full[t] == "train"][:20] + TEST[:5]
    with caplog.at_level(logging.WARNING, logger="src.data.splits"):
        assert "dev" not in assign_splits(subset, official, 0.15, 42).values()
    assert any("few or no dev" in r.getMessage() for r in caplog.records)


def test_assign_splits_hash_fallback():
    titles = [f"CONTRACT_{i}" for i in range(3000)]
    splits = assign_splits(titles, None, dev_fraction=0.15, seed=42)
    assert splits == assign_splits(titles, {}, dev_fraction=0.15, seed=42)
    # pinned across processes: sha1 buckets, never Python's salted hash()
    assert [splits[f"CONTRACT_{i}"] for i in range(12)] == [
        "train", "train", "test", "dev", "train", "train", "dev", "train", "train", "test",
        "train", "train"]
    counts = collections.Counter(splits.values())
    assert abs(counts["train"] / 3000 - 0.70) < 0.03
    assert abs(counts["dev"] / 3000 - 0.15) < 0.03
    assert abs(counts["test"] / 3000 - 0.15) < 0.03


# --------------------------------------------------------------------------- #
# real CUAD data (skipped when the file is absent)
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def cuad_entries() -> list[dict]:
    return load_cuad_json(CUAD_JSON)


def collapse_whitespace(text: str) -> str:
    """Independent reference: drop zero-width joiners/controls, straighten quotes, collapse ws."""
    text = re.sub(r"[‌‍⁠\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f]", "", text)
    text = re.sub(r"[‘’‚‛]", "'", re.sub(r"[“”„‟]", '"', text))
    return re.sub(r"[\s​﻿]+", " ", text).strip()


@needs_cuad
def test_real_cuad_first_five_contracts_align(cuad_entries):
    normalizer = TextNormalizer()
    docs, results = contracts_from_entries(cuad_entries, normalizer, limit=5)
    assert len(docs) == 5
    records = load_annotations(cuad_entries, {d.title: d for d in docs}, results)
    assert len(records) > 100
    ok = sum(r.alignment_ok for r in records)
    assert ok / len(records) >= 0.99
    docs_by_id = {d.document_id: d for d in docs}
    for r in records:
        doc = docs_by_id[r.document_id]
        assert doc.normalized_text[r.normalized_start:r.normalized_end] == \
            r.normalized_answer_text
        assert " ".join(r.normalized_answer_text.split()) == collapse_whitespace(r.answer_text)
        assert r.category in NATURAL_QUESTIONS
    for doc in docs:
        assert doc.normalized_text == normalizer.normalize(doc.normalized_text).text


@needs_cuad
def test_real_cuad_titles_ids_and_display_names(cuad_entries):
    titles = [e["title"] for e in cuad_entries]
    assert len(titles) == 510
    ids = [make_document_id(t) for t in titles]
    assert ids == [make_document_id(t) for t in titles]
    assert len(set(ids)) == len(titles)
    assert all(re.fullmatch(r"[a-z0-9_]+", i) and len(i) <= 89 for i in ids)

    names = [make_display_name(t) for t in titles]
    assert names == [make_display_name(t) for t in titles]
    assert all(n and n == n.strip() and "  " not in n and "_" not in n for n in names)
    assert not any(re.search(r"\d{2} \d{2} \d{4}|EX-\d|(^| )\d+-", n) for n in names)
    # The title heuristic only collides for the same company filing the same agreement
    # type more than once (3 pairs in CUAD v1); document_id keeps them distinct.
    groups = collections.defaultdict(list)
    for title, name in zip(titles, names, strict=True):
        groups[name].append(title)
    collisions = {n: ts for n, ts in groups.items() if len(ts) > 1}
    assert len(names) - len(groups) <= 3
    for ts in collisions.values():
        assert len({t.rsplit("_", 1)[-1] for t in ts}) == 1


@needs_split
def test_real_official_split_assignment_is_pinned():
    official = load_official_split(SPLIT_DIR)
    assert {k: len(v) for k, v in official.items()} == {"train": 408, "test": 102}
    splits = assign_splits(sorted(official["train"] | official["test"]), official, 0.10, 42)
    assert collections.Counter(splits.values()) == {"train": 367, "dev": 41, "test": 102}
    assert {t for t, s in splits.items() if s == "test"} == official["test"]
    dev = sorted(t for t, s in splits.items() if s == "dev")
    assert dev[0] == "ADAMSGOLFINC_03_21_2005-EX-10.17-ENDORSEMENT AGREEMENT"
    # stable between separate prepare_data / build_index / evaluation processes
    assert hashlib.sha1("\n".join(dev).encode()).hexdigest() == \
        "701ee5a04e893c92377dd9960453363a22362865"

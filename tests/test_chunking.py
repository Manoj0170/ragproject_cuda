"""Tests for src/chunking (spec section 2). Fast tests use offline fake token counters only."""
from __future__ import annotations

import json
import random
import re
from itertools import pairwise

import pytest

from src.chunking.chunk_utils import (
    HFTokenCounter,
    TokenCounter,
    WhitespaceTokenCounter,
    link_neighbors,
    make_chunk_id,
    token_groups,
    token_windows,
)
from src.chunking.clause_chunker import ClauseChunker, detect_boundaries
from src.config import load_config, resolve_path
from src.data.schemas import Chunk, ContractDocument

WS = WhitespaceTokenCounter()

CONTRACT = """MASTER SUPPLY AGREEMENT

This Master Supply Agreement is made between Alpha Corp. and Beta LLC on March 1, 2020.

ARTICLE I
DEFINITIONS
1.1 Products. "Products" means the goods listed in Schedule A.
1.2 Territory. "Territory" means the United States, where sales of up to
1.5 million units per year are expected.

ARTICLE II
SUPPLY AND PAYMENT
2.1 Orders. Buyer shall submit purchase orders in writing.
(a) Each order shall specify quantity and delivery date.
(b) Seller shall confirm each order within five days.
(iv) Seller may reject orders exceeding capacity.
2.2 Price. The price is USD 12.50 per unit, as adjusted under
Section 5 of this Agreement.

SECTION 3 TERM
The term of this Agreement is five years.

Section 4. Termination
Either party may terminate this Agreement upon thirty days notice.

SECTION 5.2 CONFIDENTIALITY
Each party shall keep the terms of this Agreement confidential.

Governing Law
This Agreement is governed by the laws of the State of New York."""


def make_doc(text: str, document_id: str = "acme_supply_1a2b3c4d") -> ContractDocument:
    return ContractDocument(document_id=document_id, title="ACME-EX-10-SUPPLY AGREEMENT",
                            display_name="ACME Supply Agreement", raw_text=text,
                            normalized_text=text)


def words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def sentences(tag: str, n: int) -> str:
    """n sentences of exactly 10 whitespace tokens each."""
    return " ".join(f"Sentence{tag}{i} {words(f'{tag}{i}w', 8)} stop." for i in range(n))


class SharedStartCounter:
    """Two tokens per word sharing a start offset, like bge-m3's bare "▁" before "3.6"."""

    def count(self, text: str) -> int:
        return 2 * WS.count(text)

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return [span for s, e in WS.token_spans(text) for span in ((s, s + 1), (s, e))]


class SubwordCounter:
    """3-character word pieces; a word starting with a digit gets an extra token sharing its
    start (bge-m3's "▁" + "3.6"). Most token starts are not word starts, as with real models.
    With `text_marker` every text also opens with a marker token, so any later substring
    recounts one token above its in-context count."""

    def __init__(self, text_marker: bool = False) -> None:
        self.text_marker = text_marker

    def count(self, text: str) -> int:
        return len(self.token_spans(text))

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        spans = []
        for n, (s, e) in enumerate(WS.token_spans(text)):
            spans.extend([(s, s + 1)] * (text[s].isdigit() + (self.text_marker and n == 0)))
            spans.extend((p, min(p + 3, e)) for p in range(s, e, 3))
        return spans


class CharCounter:
    """Every character is a token."""

    def count(self, text: str) -> int:
        return len(text)

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        return [(i, i + 1) for i in range(len(text))]


class CaseMarkerCounter:
    """One token per word plus a marker for a capitalised word that is not the text's first
    word, so a joined text recounts above the sum of its separately counted parts."""

    def count(self, text: str) -> int:
        return len(self.token_spans(text))

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        spans = []
        for n, (s, e) in enumerate(WS.token_spans(text)):
            if n and text[s].isupper():
                spans.append((s, s + 1))
            spans.append((s, e))
        return spans


SUB = SubwordCounter()
LEGAL_WORDS = ["Licensee", "shall", "pay", "3.6", "per", "cent", "notwithstanding", "12.50",
               "of", "the", "Agreement.", "Section", "4.2", "Confidential"]


def legal_words(n: int) -> str:
    return " ".join(LEGAL_WORDS[i % len(LEGAL_WORDS)] for i in range(n))


def assert_word_boundaries(text: str, chunks: list[Chunk]) -> None:
    """Every chunk starts at a word start and every chunk but the last ends before whitespace."""
    for prev, nxt in pairwise(chunks):
        assert text[prev.end_char].isspace(), f"mid-word end: {text[prev.end_char - 12:][:24]!r}"
        assert text[nxt.start_char - 1].isspace(), f"mid-word start: {nxt.text[:12]!r}"


def assert_chunk_invariants(doc: ContractDocument, chunks: list[Chunk], counter: TokenCounter,
                            max_tokens: int, strategy: str) -> None:
    text = doc.normalized_text
    covered = bytearray(len(text))
    id_pattern = re.compile(rf"^{re.escape(doc.document_id)}_chunk_\d{{4}}$")
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_id == make_chunk_id(doc.document_id, i)
        assert id_pattern.match(chunk.chunk_id)
        assert chunk.chunk_index == i
        assert chunk.document_id == doc.document_id
        assert chunk.display_name == doc.display_name
        assert chunk.chunking_strategy == strategy
        assert chunk.text == text[chunk.start_char:chunk.end_char]
        assert chunk.text and chunk.text == chunk.text.strip()
        assert chunk.token_count == counter.count(chunk.text)
        assert chunk.token_count <= max_tokens
        assert chunk.previous_chunk_id == (chunks[i - 1].chunk_id if i else None)
        assert chunk.next_chunk_id == (chunks[i + 1].chunk_id if i + 1 < len(chunks) else None)
        if i:
            assert chunk.start_char > chunks[i - 1].start_char
            assert chunk.end_char > chunks[i - 1].end_char
        covered[chunk.start_char:chunk.end_char] = b"\x01" * (chunk.end_char - chunk.start_char)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    uncovered = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
    assert not uncovered, f"uncovered non-whitespace at {uncovered[:5]}"


# --------------------------------------------------------------------------- #
# chunk_utils
# --------------------------------------------------------------------------- #

def test_whitespace_counter_counts_and_spans():
    text = "  Grant of\tLicense.\n\n1.1  Scope "
    assert WS.count(text) == 5
    spans = WS.token_spans(text)
    assert [text[s:e] for s, e in spans] == ["Grant", "of", "License.", "1.1", "Scope"]
    assert WS.count("") == 0 and WS.token_spans("   ") == []


def test_make_chunk_id_format():
    assert make_chunk_id("doc_ab12cd34", 7) == "doc_ab12cd34_chunk_0007"
    assert make_chunk_id("d", 12345) == "d_chunk_12345"


def test_link_neighbors_sets_index_and_neighbours():
    chunks = [Chunk(chunk_id=f"d_chunk_{i:04d}", document_id="d", display_name="D", chunk_index=99,
                    text="x", start_char=i, end_char=i + 1, token_count=1) for i in range(3)]
    linked = link_neighbors(chunks)
    assert [c.chunk_index for c in linked] == [0, 1, 2]
    assert [c.previous_chunk_id for c in linked] == [None, "d_chunk_0000", "d_chunk_0001"]
    assert [c.next_chunk_id for c in linked] == ["d_chunk_0001", "d_chunk_0002", None]
    assert chunks[0].chunk_index == 99  # inputs are not mutated
    other = chunks[0].model_copy(update={"document_id": "e"})
    with pytest.raises(ValueError):
        link_neighbors([chunks[1], other])


def test_token_windows_cover_range_with_overlap():
    text = "  " + words("t", 25) + "  "
    windows = token_windows(text, 0, len(text), WS, size=10, overlap=3)
    assert [text[s:e].split()[0] for s, e, _ in windows] == ["t0", "t7", "t14", "t21"]
    assert [n for _, _, n in windows] == [10, 10, 10, 4]
    for s, e, n in windows:
        assert WS.count(text[s:e]) == n and text[s:e] == text[s:e].strip()
    with pytest.raises(ValueError):
        token_windows(text, 0, len(text), WS, size=5, overlap=5)


def test_token_groups_merge_shared_starts_and_count_tokens():
    text = "x 3.6  4.2 y"
    assert token_groups(SharedStartCounter(), text, 2, 10) == ([2, 7], [0, 2, 4])
    # a token starting in whitespace joins the group of the next non-whitespace character
    space_tokens = type("SpaceTokens", (), {
        "token_spans": lambda self, t: [m.span() for m in re.finditer(r"\S+|\s+", t)]})()
    assert token_groups(space_tokens, text, 0, len(text)) == ([0, 2, 7, 11], [0, 1, 3, 5, 7])


class CallCountingCounter(SubwordCounter):
    def __init__(self, text_marker: bool) -> None:
        super().__init__(text_marker)
        self.calls = 0

    def count(self, text: str) -> int:
        self.calls += 1
        return super().count(text)


@pytest.mark.parametrize("size, overlap, text_marker", [
    (40, 10, False), (25, 0, False), (60, 25, False), (40, 10, True), (25, 0, True)])
def test_token_windows_subword_cuts_snap_to_word_starts(size, overlap, text_marker):
    text = legal_words(300)
    counter = CallCountingCounter(text_marker)
    windows = token_windows(text, 0, len(text), counter, size, overlap)
    assert len(windows) > 5
    if text_marker:  # recounts run over the in-context estimate and must re-snap
        assert counter.calls > len(windows)
    else:  # ends are chosen by real token counts, not collapsed starts: one recount per window
        assert counter.calls == len(windows)
    for s, e, n in windows:
        assert n == counter.count(text[s:e]) <= size
    for (ps, pe, pn), (s, e, _) in pairwise(windows):
        assert s > ps and e > pe
        assert text[pe] == " " and text[s - 1] == " ", (text[ps:pe][-15:], text[s:e][:15])
        assert pn > size // 2  # snapping back never discards more than half a window
        assert 0 < SUB.count(text[s:pe]) <= overlap if overlap else s > pe


def test_token_windows_never_nest_after_long_unbroken_runs():
    url = "http://www.licensor-payments.example.com/accounts/receivable/ref=AB12CD34EF56GH78/"
    cases = [
        ("Section ))[ß(;ß;", CharCounter(), 3, 1),  # used to emit 'ion' (4, 7) then 'n' (6, 7)
        (f"The Licensee shall pay the fees set out below to the account at {url} within "
         "thirty days of invoice.", SUB, 12, 10),
    ]
    rng = random.Random(7)
    pieces = [*LEGAL_WORDS, url, "))[ß(;ß;", "(a)"]
    for _ in range(150):
        text = "".join(rng.choice(pieces) + rng.choice([" ", "", "\n\n", "  "])
                       for _ in range(rng.randint(1, 60)))
        size = rng.randint(3, 50)  # a text-marked "3.6" alone is 3 tokens
        counter = rng.choice([WS, SharedStartCounter(), SUB, SubwordCounter(text_marker=True),
                              CharCounter()])
        cases.append((text, counter, size, rng.randint(0, size - 1)))
    for text, counter, size, overlap in cases:
        windows = token_windows(text, 0, len(text), counter, size, overlap)
        covered = bytearray(len(text))
        for s, e, n in windows:
            assert text[s:e] == text[s:e].strip() and n == counter.count(text[s:e]) <= size
            covered[s:e] = b"\x01" * (e - s)
        for (ps, pe, _), (s, e, _) in pairwise(windows):
            assert s > ps and e > pe, (text, size, overlap, (ps, pe), (s, e))
        assert all(ch.isspace() or covered[i] for i, ch in enumerate(text))


def test_token_cap_is_hard_even_for_shared_start_tokens():
    shared = SharedStartCounter()
    text = "3.6 4.2 5.1"
    assert token_windows(text, 0, len(text), shared, size=2) == [(0, 3, 2), (4, 7, 2), (8, 11, 2)]
    # one start offset holds 2 tokens, so no window of <= 1 token exists: fail loudly
    with pytest.raises(ValueError, match="size=1"):
        token_windows(text, 0, len(text), shared, size=1)
    with pytest.raises(ValueError):
        ClauseChunker(shared, target_tokens=1, max_tokens=1, overlap_tokens=0,
                      min_tokens=0).chunk(make_doc(text))


# --------------------------------------------------------------------------- #
# Boundary detection
# --------------------------------------------------------------------------- #

def test_detect_boundaries_on_synthetic_contract():
    found = [
        (CONTRACT[b.start:].split("\n", 1)[0], b.kind, b.heading, b.heading_line)
        for b in detect_boundaries(CONTRACT)
    ]
    assert found == [
        ("MASTER SUPPLY AGREEMENT", "heading", "MASTER SUPPLY AGREEMENT", True),
        ("ARTICLE I", "section", "ARTICLE I", True),
        ("DEFINITIONS", "heading", "DEFINITIONS", True),
        ('1.1 Products. "Products" means the goods listed in Schedule A.', "numbered",
         "1.1 Products", False),
        ('1.2 Territory. "Territory" means the United States, where sales of up to', "numbered",
         "1.2 Territory", False),
        ("ARTICLE II", "section", "ARTICLE II", True),
        ("SUPPLY AND PAYMENT", "heading", "SUPPLY AND PAYMENT", True),
        ("2.1 Orders. Buyer shall submit purchase orders in writing.", "numbered", "2.1 Orders",
         False),
        ("(a) Each order shall specify quantity and delivery date.", "enumerated", None, False),
        ("(b) Seller shall confirm each order within five days.", "enumerated", None, False),
        ("(iv) Seller may reject orders exceeding capacity.", "enumerated", None, False),
        ("2.2 Price. The price is USD 12.50 per unit, as adjusted under", "numbered", "2.2 Price",
         False),
        ("SECTION 3 TERM", "section", "SECTION 3 TERM", True),
        ("Section 4. Termination", "section", "Section 4. Termination", True),
        ("SECTION 5.2 CONFIDENTIALITY", "section", "SECTION 5.2 CONFIDENTIALITY", True),
        ("Governing Law", "heading", "Governing Law", True),
    ]


@pytest.mark.parametrize("line", [
    "1.5 million units per year are expected.",       # amount at a line start
    "10.6 percent of Net Sales shall be paid.",
    "Section 5 of this Agreement shall survive.",      # wrapped cross-reference
    "2019 was the first Contract Year.",               # year
    "7 General terms",                                 # bare integer (page numbers etc.)
    "The fee of 1.5 million is due under Section 4.2 Payment.",  # markers mid-line only
])
def test_no_boundary_for_numbers_and_references(line):
    text = f"The parties agree as follows:\n{line}\nEnd of clause."
    assert detect_boundaries(text) == []


def test_heading_line_guards():
    wrapped = "The Supplier shall deliver the goods to\nBuyer Warehouse Locations\nwithin ten days."
    assert detect_boundaries(wrapped) == []
    title_case_at_eof = "Payment is due.\n\nFinal Words"
    assert detect_boundaries(title_case_at_eof) == []
    caps_at_eof = "Payment is due.\n\nSIGNATURE PAGE"
    assert [b.heading for b in detect_boundaries(caps_at_eof)] == ["SIGNATURE PAGE"]
    running_header = "\n\n".join(["Acme Confidential\nText one.", "Payment Terms\nText two.",
                                  "Acme Confidential\nText three.", "Acme Confidential\nEnd."])
    assert [b.heading for b in detect_boundaries(running_header)] == ["Payment Terms"]


# --------------------------------------------------------------------------- #
# ClauseChunker
# --------------------------------------------------------------------------- #

def test_clause_chunker_invariants_on_synthetic_contract():
    doc = make_doc(CONTRACT)
    chunks = ClauseChunker(WS, target_tokens=25, max_tokens=40, overlap_tokens=5,
                           min_tokens=8).chunk(doc)
    assert len(chunks) > 1
    assert_chunk_invariants(doc, chunks, WS, 40, "clause")


def test_clause_units_and_section_titles():
    doc = make_doc(CONTRACT)
    # target=1 and min=0 keep every clause unit in its own chunk
    chunks = ClauseChunker(WS, target_tokens=1, max_tokens=40, overlap_tokens=5,
                           min_tokens=0).chunk(doc)
    assert_chunk_invariants(doc, chunks, WS, 40, "clause")
    got = [(c.text.split("\n", 1)[0], c.section_title) for c in chunks]
    assert got == [
        ("MASTER SUPPLY AGREEMENT", "MASTER SUPPLY AGREEMENT"),
        ("ARTICLE I", "DEFINITIONS - 1.1 Products"),       # heading-only lines glue forward
        ('1.2 Territory. "Territory" means the United States, where sales of up to',
         "1.2 Territory"),
        ("ARTICLE II", "SUPPLY AND PAYMENT - 2.1 Orders"),
        ("(a) Each order shall specify quantity and delivery date.",
         "SUPPLY AND PAYMENT - 2.1 Orders"),                # inherits the nearest heading
        ("(b) Seller shall confirm each order within five days.",
         "SUPPLY AND PAYMENT - 2.1 Orders"),
        ("(iv) Seller may reject orders exceeding capacity.", "SUPPLY AND PAYMENT - 2.1 Orders"),
        ("2.2 Price. The price is USD 12.50 per unit, as adjusted under", "2.2 Price"),
        ("SECTION 3 TERM", "SECTION 3 TERM"),
        ("Section 4. Termination", "Section 4. Termination"),
        ("SECTION 5.2 CONFIDENTIALITY", "SECTION 5.2 CONFIDENTIALITY"),
        ("Governing Law", "Governing Law"),
    ]
    assert "1.5 million units" in chunks[2].text  # the amount line stayed inside clause 1.2


def test_oversize_clause_split_by_sentences_with_overlap():
    text = f"1.1 Big Clause. {sentences('a', 12)}\n1.2 Small Clause. Short text here."
    doc = make_doc(text)
    chunks = ClauseChunker(WS, target_tokens=40, max_tokens=60, overlap_tokens=10,
                           min_tokens=0).chunk(doc)
    assert_chunk_invariants(doc, chunks, WS, 60, "clause")
    assert [c.token_count for c in chunks] == [33, 50, 50, 20, 6]
    big_end = text.index("\n1.2")
    pieces = chunks[:4]
    assert all(c.end_char <= big_end for c in pieces)
    assert all(c.section_title == "1.1 Big Clause" for c in pieces)
    for prev, nxt in pairwise(pieces):
        assert nxt.start_char < prev.end_char
        assert WS.count(text[nxt.start_char:prev.end_char]) == 10
    # base pieces start at sentence starts (overlap begins 10 tokens earlier = a sentence start)
    assert all(c.text.startswith("Sentencea") for c in pieces[1:])
    # no overlap across different clause units
    assert chunks[4].start_char > chunks[3].end_char
    assert chunks[4].section_title == "1.2 Small Clause"


def test_oversize_clause_split_by_paragraphs_first():
    paragraphs = [f"{sentences(f'p{k}', 1)} {words(f'p{k}x', 5)}" for k in range(6)]  # 15 tokens
    text = "3.1 Para Clause.\n\n" + "\n\n".join(paragraphs)
    doc = make_doc(text)
    chunks = ClauseChunker(WS, target_tokens=40, max_tokens=60, overlap_tokens=10,
                           min_tokens=0).chunk(doc)
    assert_chunk_invariants(doc, chunks, WS, 60, "clause")
    assert [c.token_count for c in chunks] == [33, 40, 40]
    for chunk in chunks:  # every piece ends exactly at a paragraph end
        assert chunk.end_char == len(text) or text[chunk.end_char:chunk.end_char + 2] == "\n\n"


def test_oversize_run_on_sentence_falls_back_to_token_windows():
    text = f"2.1 Run On. {words('Word', 150)}"  # one 150-token sentence, no terminal punctuation
    doc = make_doc(text)
    chunks = ClauseChunker(WS, target_tokens=40, max_tokens=60, overlap_tokens=10,
                           min_tokens=5).chunk(doc)
    assert_chunk_invariants(doc, chunks, WS, 60, "clause")
    # 3-token heading piece merged into the first window (min_tokens), then 40 + 10 overlap
    assert [c.token_count for c in chunks] == [43, 50, 50, 40]
    for prev, nxt in pairwise(chunks):
        assert WS.count(text[nxt.start_char:prev.end_char]) == 10
        assert text[nxt.start_char - 1] == " "  # starts snap to whitespace


def test_shared_token_start_offsets_keep_document_order():
    counter = SharedStartCounter()
    text = f"1.1 Intro Clause. Short.\n3.6 Payments. {words('Word', 150)}"
    doc = make_doc(text)
    chunks = ClauseChunker(counter, target_tokens=40, max_tokens=60, overlap_tokens=10,
                           min_tokens=0).chunk(doc)
    assert_chunk_invariants(doc, chunks, counter, 60, "clause")
    assert sum(c.start_char < p.end_char for p, c in pairwise(chunks)) >= 3  # overlaps happened


def test_subword_counter_chunks_start_and_end_at_word_starts():
    text = (f"1.1 Intro Clause. Short.\n4.2 Payments. {legal_words(40)}. "
            f"{legal_words(35)}. {legal_words(120)}\n\n{legal_words(90)}")
    doc = make_doc(text)
    clause = ClauseChunker(SUB, target_tokens=60, max_tokens=90, overlap_tokens=15,
                           min_tokens=0).chunk(doc)
    assert_chunk_invariants(doc, clause, SUB, 90, "clause")
    assert sum(c.start_char < p.end_char for p, c in pairwise(clause)) >= 4  # overlaps happened
    assert all(SUB.count(text[n.start_char:p.end_char]) <= 15 for p, n in pairwise(clause))
    assert_word_boundaries(text, clause)


def test_piece_budget_leaves_room_for_overlap():
    text = f"2.1 Run On. {words('Word', 150)}"
    doc = make_doc(text)
    # target 50 > max 60 - overlap 20: split pieces hold 40 tokens so 40 + 20 overlap fit
    chunks = ClauseChunker(WS, target_tokens=50, max_tokens=60, overlap_tokens=20,
                           min_tokens=0).chunk(doc)
    assert_chunk_invariants(doc, chunks, WS, 60, "clause")
    assert [c.token_count for c in chunks] == [3, 42, 60, 60, 50]
    assert [WS.count(text[n.start_char:p.end_char]) for p, n in pairwise(chunks)] == [2, 20, 20, 20]


def test_overlap_halves_when_joined_piece_recounts_over_max():
    counter = CaseMarkerCounter()
    # sentences of 11 words: 11 tokens alone, 12 after other text (capital marker); pieces of
    # 4 sentences hold 47 tokens, and 10 overlap + 47 + 1 marker = 58 > 57 forces halving
    text = " ".join(f"Sentence{k} {words(f'k{k}w', 10)}." for k in range(12))
    doc = make_doc(text)
    chunks = ClauseChunker(counter, target_tokens=47, max_tokens=57, overlap_tokens=10,
                           min_tokens=0).chunk(doc)
    assert_chunk_invariants(doc, chunks, counter, 57, "clause")
    assert [c.token_count for c in chunks] == [47, 53, 53]
    assert [counter.count(text[n.start_char:p.end_char]) for p, n in pairwise(chunks)] == [5, 5]
    assert_word_boundaries(text, chunks)


def test_tiny_clause_merges_into_neighbour():
    text = (f"1.1 Alpha Clause. {words('a', 27)}\n1.2 Tiny. Ok.\n"
            f"1.3 Gamma Clause. {words('g', 27)}")
    doc = make_doc(text)
    chunks = ClauseChunker(WS, target_tokens=31, max_tokens=70, overlap_tokens=0,
                           min_tokens=10).chunk(doc)
    assert_chunk_invariants(doc, chunks, WS, 70, "clause")
    assert [c.token_count for c in chunks] == [33, 30]
    assert chunks[0].text.endswith("1.2 Tiny. Ok.")

    # the hard cap wins over min_tokens: merging would exceed max_tokens
    capped = ClauseChunker(WS, target_tokens=31, max_tokens=32, overlap_tokens=0,
                           min_tokens=10).chunk(doc)
    assert_chunk_invariants(doc, capped, WS, 32, "clause")
    assert [c.token_count for c in capped] == [30, 3, 30]


def test_tiny_preamble_merges_forward():
    text = f"Preamble words.\n1.1 Big Clause. {words('b', 27)}"
    doc = make_doc(text)
    chunks = ClauseChunker(WS, target_tokens=25, max_tokens=40, overlap_tokens=0,
                           min_tokens=10).chunk(doc)
    assert_chunk_invariants(doc, chunks, WS, 40, "clause")
    assert len(chunks) == 1 and chunks[0].token_count == 32


def test_many_tiny_clauses_are_packed():
    text = "\n".join(f"({chr(97 + i)}) item text here." for i in range(20))
    doc = make_doc(text)
    chunks = ClauseChunker(WS, target_tokens=20, max_tokens=30, overlap_tokens=5,
                           min_tokens=10).chunk(doc)
    assert_chunk_invariants(doc, chunks, WS, 30, "clause")
    assert [c.token_count for c in chunks] == [20, 20, 20, 20]


def test_clause_chunker_empty_and_invalid_config():
    assert ClauseChunker(WS).chunk(make_doc("")) == []
    assert ClauseChunker(WS).chunk(make_doc("  \n\n ")) == []
    with pytest.raises(ValueError):
        ClauseChunker(WS, target_tokens=100, max_tokens=50)
    with pytest.raises(ValueError):
        ClauseChunker(WS, target_tokens=50, max_tokens=60, min_tokens=70)
    with pytest.raises(ValueError):
        ClauseChunker(WS, target_tokens=50, max_tokens=60, overlap_tokens=60)


# --------------------------------------------------------------------------- #
# Real CUAD data
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def cuad_entries() -> list[dict]:
    path = resolve_path(load_config()["paths"]["cuad_json"])
    if not path.exists():
        pytest.skip(f"CUAD data not found at {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)["data"][:3]


def contract_text(raw: str, text_form: str) -> str:
    if text_form == "raw":  # un-normalized CUAD text: long space runs, blank-line stacks
        return raw
    return pytest.importorskip("src.data.normalizer").TextNormalizer().normalize(raw).text


@pytest.mark.parametrize("text_form", ["raw", "normalized"])
def test_real_cuad_contracts_smoke(cuad_entries, text_form):
    chunking = load_config()["chunking"]
    clause = ClauseChunker(WS, target_tokens=chunking["target_tokens"],
                           max_tokens=chunking["max_tokens"],
                           overlap_tokens=chunking["overlap_tokens"],
                           min_tokens=chunking["min_tokens"])
    for n, entry in enumerate(cuad_entries):
        raw = entry["paragraphs"][0]["context"]
        doc = ContractDocument(document_id=f"cuad_{n}", title=entry["title"],
                               display_name=entry["title"], raw_text=raw,
                               normalized_text=contract_text(raw, text_form))
        clause_chunks = clause.chunk(doc)
        assert len(clause_chunks) > 1
        assert_chunk_invariants(doc, clause_chunks, WS, chunking["max_tokens"], "clause")
        assert any(c.section_title for c in clause_chunks)


@pytest.mark.slow
def test_hf_token_counter_bge_m3_invariants(cuad_entries):
    chunking = load_config()["chunking"]
    counter = HFTokenCounter(chunking["tokenizer"])
    sample = "1.1 Grant and Acceptance. Company hereby appoints Distributor."
    spans = counter.token_spans(sample)
    assert counter.count(sample) == len(spans) > 0
    assert all(0 <= s <= e <= len(sample) for s, e in spans)
    assert counter.tokenizer is HFTokenCounter(chunking["tokenizer"]).tokenizer  # cached

    raw = cuad_entries[0]["paragraphs"][0]["context"]
    doc = ContractDocument(document_id="cuad_0", title=cuad_entries[0]["title"],
                           display_name="CUAD 0", raw_text=raw, normalized_text=raw)
    clause = ClauseChunker(counter, target_tokens=chunking["target_tokens"],
                           max_tokens=chunking["max_tokens"],
                           overlap_tokens=chunking["overlap_tokens"],
                           min_tokens=chunking["min_tokens"])
    assert_chunk_invariants(doc, clause.chunk(doc), counter, chunking["max_tokens"], "clause")

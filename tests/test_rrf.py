"""Hand-computed tests for weighted Reciprocal Rank Fusion."""
from __future__ import annotations

import itertools

import pytest

from src.data.schemas import RetrievedChunk
from src.retrieval.rrf import reciprocal_rank_fusion


def _chunk(cid: str, **fields) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, document_id="doc", text=f"text {cid}", start_char=0,
                          end_char=10, **fields)


def _dense(*ids: str) -> list[RetrievedChunk]:
    return [_chunk(c, dense_score=1.0 - 0.1 * i, dense_rank=i + 1) for i, c in enumerate(ids)]


def _sparse(*ids: str) -> list[RetrievedChunk]:
    return [_chunk(c, sparse_score=20.0 - 2 * i, sparse_rank=i + 1) for i, c in enumerate(ids)]


def _ids(chunks: list[RetrievedChunk]) -> list[str]:
    return [c.chunk_id for c in chunks]


def test_basic_fusion_order_scores_and_ranks():
    # k=60: a = 1/61 + 1/63, b = 1/62 + 1/61, c = 1/63 (dense only), d = 1/62 (sparse only)
    fused = reciprocal_rank_fusion({"dense": _dense("a", "b", "c"),
                                    "sparse": _sparse("b", "d", "a")}, k=60)
    assert _ids(fused) == ["b", "a", "d", "c"]
    assert [c.rrf_rank for c in fused] == [1, 2, 3, 4]
    expected = [1 / 61 + 1 / 62, 1 / 61 + 1 / 63, 1 / 62, 1 / 63]
    assert [c.rrf_score for c in fused] == pytest.approx(expected, rel=1e-12)


def test_per_leg_scores_and_ranks_are_carried():
    fused = {c.chunk_id: c for c in reciprocal_rank_fusion(
        {"dense": _dense("a", "b", "c"), "sparse": _sparse("b", "d", "a")})}
    a = fused["a"]
    assert (a.dense_score, a.dense_rank, a.sparse_score, a.sparse_rank) == (1.0, 1, 16.0, 3)
    # chunk present in only one leg: the other leg's fields are None
    c, d = fused["c"], fused["d"]
    assert (c.dense_score, c.dense_rank) == (pytest.approx(0.8), 3)
    assert (c.sparse_score, c.sparse_rank) == (None, None)
    assert (d.dense_score, d.dense_rank) == (None, None)
    assert (d.sparse_score, d.sparse_rank) == (18.0, 2)
    assert c.text == "text c" and c.document_id == "doc"


def test_leg_rank_is_position_and_absent_leg_fields_are_reset():
    # input *_rank fields disagree with positions, and each leg's chunks carry stale values
    # for the other leg: fusion must use positions and reset the absent leg to None
    dense = [_chunk(c, dense_score=0.9 - 0.1 * i, dense_rank=99, sparse_score=5.0,
                    sparse_rank=7) for i, c in enumerate(["a", "b"])]
    sparse = [_chunk(c, sparse_score=30.0 - i, sparse_rank=99, dense_score=0.1, dense_rank=42)
              for i, c in enumerate(["c", "b"])]
    fused = {c.chunk_id: c for c in reciprocal_rank_fusion({"dense": dense, "sparse": sparse})}
    a, b, c = fused["a"], fused["b"], fused["c"]
    assert (a.dense_score, a.dense_rank, a.sparse_score, a.sparse_rank) == (0.9, 1, None, None)
    assert (b.dense_score, b.dense_rank, b.sparse_score, b.sparse_rank) == (
        pytest.approx(0.8), 2, 29.0, 2)
    assert (c.dense_score, c.dense_rank, c.sparse_score, c.sparse_rank) == (None, None, 30.0, 1)


def test_weights_change_order():
    lists = {"dense": _dense("a", "b"), "sparse": _sparse("b", "a")}
    # dense weight 2: a = 2/61 + 1/62 > b = 2/62 + 1/61
    fused = reciprocal_rank_fusion(lists, k=60, weights={"dense": 2.0, "sparse": 1.0})
    assert _ids(fused) == ["a", "b"]
    assert fused[0].rrf_score == pytest.approx(2 / 61 + 1 / 62, rel=1e-12)
    assert fused[1].rrf_score == pytest.approx(2 / 62 + 1 / 61, rel=1e-12)
    # sparse weight 2 flips it
    assert _ids(reciprocal_rank_fusion(lists, weights={"dense": 1.0, "sparse": 2.0})) == [
        "b", "a"]


def test_missing_weight_defaults_to_one_and_zero_weight_leg_contributes_nothing():
    lists = {"dense": _dense("a"), "sparse": _sparse("b")}
    fused = reciprocal_rank_fusion(lists, k=60, weights={"dense": 0.0})
    assert _ids(fused) == ["b", "a"]
    assert fused[0].rrf_score == pytest.approx(1 / 61)
    assert fused[1].rrf_score == 0.0


def test_ties_broken_by_best_individual_rank_then_chunk_id():
    # k=0 gives exact fractions:
    # p=1, r=1 (best rank 1) -> by id: p, r
    # b=1/2 (best 2), s=1/2 (best 2), a=1/4+1/4=1/2 (best 4) -> b, s, a
    # q=1/3, t=1/3 (best 3) -> q, t
    lists = {"dense": _dense("p", "b", "q", "a"), "sparse": _sparse("r", "s", "t", "a")}
    fused = reciprocal_rank_fusion(lists, k=0)
    assert _ids(fused) == ["p", "r", "b", "s", "a", "q", "t"]
    assert [c.rrf_score for c in fused] == [1.0, 1.0, 0.5, 0.5, 0.5, 1 / 3, 1 / 3]


def test_exact_tie_across_three_legs_is_independent_of_leg_order():
    # k=60, equal weights: a ranks (2, 7, 1) and b ranks (1, 2, 7), so both score
    # 1/61 + 1/62 + 1/67 with best rank 1 -> chunk_id decides. Naive float accumulation gets
    # this wrong for some leg orders (e.g. (1/62 + 1/61) + 1/67 != (1/67 + 1/62) + 1/61).
    legs = {
        "l0": [_chunk("b"), _chunk("a")],
        "l1": [_chunk("x1"), _chunk("b"), *(_chunk(f"x{i}") for i in range(2, 6)), _chunk("a")],
        "l2": [_chunk("a"), *(_chunk(f"y{i}") for i in range(5)), _chunk("b")],
    }
    expected = 1 / 61 + 1 / 62 + 1 / 67
    orders = set()
    for names in itertools.permutations(legs):
        fused = reciprocal_rank_fusion({name: legs[name] for name in names}, k=60)
        assert fused[0].rrf_score == fused[1].rrf_score == pytest.approx(expected, rel=1e-15)
        orders.add(tuple(_ids(fused)))
    assert len(orders) == 1
    assert list(orders.pop())[:2] == ["a", "b"]


def test_tie_break_applies_to_weights_not_representable_in_binary():
    # k=2: c0 = 0.3 / (2 + 1) and c2 = 1 / (2 + 8) are both exactly 1/10, but naive floats
    # give 0.09999999999999999 < 0.1. Best rank (1 vs 8) must put c0 first.
    fillers = [_chunk(f"f{i}") for i in range(7)]
    fused = reciprocal_rank_fusion({"y": [_chunk("c0")], "x": [*fillers, _chunk("c2")]}, k=2,
                                   weights={"y": 0.3, "x": 1.0})
    ids = _ids(fused)
    assert ids.index("c0") == ids.index("c2") - 1
    assert fused[ids.index("c0")].rrf_score == fused[ids.index("c2")].rrf_score == 0.1


def test_tie_break_with_tuned_weights_at_default_k():
    # dense 0.6 / sparse 0.4, k=60: q (dense 3, sparse 24) and p (dense 10, sparse 10) both
    # score exactly 1/70 (fsum of floats would put p ahead); q's best rank 3 beats p's 10
    dense = [_chunk(c) for c in ["d1", "d2", "q", "d4", "d5", "d6", "d7", "d8", "d9", "p"]]
    sparse = [*(_chunk(f"s{i}") for i in range(1, 10)), _chunk("p"),
              *(_chunk(f"s{i}") for i in range(11, 24)), _chunk("q")]
    fused = reciprocal_rank_fusion({"dense": dense, "sparse": sparse}, k=60,
                                   weights={"dense": 0.6, "sparse": 0.4})
    assert _ids(fused)[:2] == ["q", "p"]
    assert fused[0].rrf_score == fused[1].rrf_score == 1 / 70


def test_top_k_truncation():
    lists = {"dense": _dense("a", "b", "c"), "sparse": _sparse("b", "d", "a")}
    fused = reciprocal_rank_fusion(lists, top_k=2)
    assert _ids(fused) == ["b", "a"]
    assert [c.rrf_rank for c in fused] == [1, 2]
    assert reciprocal_rank_fusion(lists, top_k=0) == []
    assert len(reciprocal_rank_fusion(lists, top_k=100)) == 4


def test_k_controls_weight_of_top_ranks():
    lists = {"dense": _dense("x", "p", "y"), "sparse": _sparse("q", "r", "y")}
    # k=0: x = 1 (dense rank 1 only) beats y = 1/3 + 1/3 = 2/3
    small = _ids(reciprocal_rank_fusion(lists, k=0))
    assert small == ["q", "x", "y", "p", "r"]
    # k=60: y = 2/63 ~ 0.0317 beats x = 1/61 ~ 0.0164
    large = _ids(reciprocal_rank_fusion(lists, k=60))
    assert large == ["y", "q", "x", "p", "r"]


def test_duplicate_within_a_leg_counts_once_at_first_position():
    fused = reciprocal_rank_fusion({"dense": _dense("a", "a", "b")}, k=60)
    assert _ids(fused) == ["a", "b"]
    assert fused[0].rrf_score == pytest.approx(1 / 61)
    assert fused[1].rrf_score == pytest.approx(1 / 63)
    assert fused[1].dense_rank == 3


def test_inputs_are_not_mutated():
    dense, sparse = _dense("a", "b"), _sparse("b", "c")
    before = ([c.model_dump() for c in dense], [c.model_dump() for c in sparse])
    fused = reciprocal_rank_fusion({"dense": dense, "sparse": sparse}, top_k=2)
    assert ([c.model_dump() for c in dense], [c.model_dump() for c in sparse]) == before
    assert all(c.rrf_score is None and c.rrf_rank is None for c in dense + sparse)
    originals = {id(c) for c in dense + sparse}
    assert all(id(c) not in originals for c in fused)


def test_single_leg_and_unknown_leg_names():
    fused = reciprocal_rank_fusion({"dense": _dense("a", "b")})
    assert _ids(fused) == ["a", "b"]
    assert fused[0].sparse_rank is None
    other = reciprocal_rank_fusion({"bm25": [_chunk("z"), _chunk("y")]}, k=1)
    assert _ids(other) == ["z", "y"]
    assert other[0].rrf_score == pytest.approx(0.5)
    assert other[0].dense_rank is None and other[0].sparse_rank is None


def test_empty_inputs():
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"dense": [], "sparse": []}) == []


@pytest.mark.parametrize("kwargs", [
    {"k": -1}, {"k": float("nan")}, {"k": float("inf")}, {"top_k": -1},
    {"weights": {"dense": -0.5}}, {"weights": {"dense": float("nan")}},
    {"weights": {"sparse": float("inf")}},
])
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError, match="must be"):
        reciprocal_rank_fusion({"dense": _dense("a")}, **kwargs)

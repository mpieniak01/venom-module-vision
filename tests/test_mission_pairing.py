"""Pairing is evaluated against exhaustive order-preserving assignments."""

from itertools import combinations, pairwise, product

import pytest

from venom_module_vision.mission_pairing import pair_receipts

MS = 1_000_000


def test_nearest_first_can_lose_a_pair():
    assert pair_receipts([10 * MS, 19 * MS], [1 * MS, 11 * MS], 10) == [(0, 0), (1, 1)]


def test_minimum_total_gap_can_require_skipping_either_stream():
    sparse = [20 * MS, 40 * MS]
    dense = [1 * MS, 19 * MS, 41 * MS, 60 * MS]
    assert pair_receipts(sparse, dense) == [(0, 1), (1, 2)]
    assert pair_receipts(dense, sparse) == [(1, 0), (2, 1)]


def test_receipt_limits_are_inclusive_without_float_rounding():
    base = 1_800_000_000_000_000_000
    assert pair_receipts([base], [base + 100 * MS]) == [(0, 0)]
    assert pair_receipts([base], [base + 100 * MS + 1]) == []
    assert pair_receipts([base], [base + 250 * MS], 250) == [(0, 0)]
    assert pair_receipts([base], [base + 1], 0) == []
    assert pair_receipts([base], [base], 0) == [(0, 0)]
    assert pair_receipts([base], [base - 3, base + 2]) == [(0, 1)]


def test_equal_cost_prefers_matching_the_current_pair():
    assert pair_receipts([10], [9, 11]) == [(0, 0)]
    assert pair_receipts([9, 11], [10]) == [(0, 0)]


@pytest.mark.parametrize(
    "bad", [(1, 2), [2, 1], [1, 1], [False], [True], [1.0], ["1"], list(range(301))]
)
def test_invalid_stream_rejected_even_with_empty_peer(bad):
    with pytest.raises(ValueError, match="invalid_receipt_times"):
        pair_receipts(bad, [])
    with pytest.raises(ValueError, match="invalid_receipt_times"):
        pair_receipts([], bad)


@pytest.mark.parametrize("bad", [-1, 251, False, 0.0, "50", None])
def test_strict_gap(bad):
    with pytest.raises(ValueError, match="invalid_receipt_gap"):
        pair_receipts([], [], bad)


def test_largest_window_preserves_all_indexes():
    stream = list(range(300))
    assert pair_receipts(stream, stream) == [(i, i) for i in range(300)]


def _oracle(a, b, limit):
    for count in reversed(range(min(len(a), len(b)) + 1)):
        totals = []
        for left, right in product(combinations(a, count), combinations(b, count)):
            gaps = [abs(x - y) for x, y in zip(left, right, strict=True)]
            if all(gap <= limit for gap in gaps):
                totals.append(sum(gaps))
        if totals:
            return count, min(totals)


def test_exhaustive_small_windows_including_missing_frames():
    times = [0, MS, 3 * MS, 4 * MS, 7 * MS]
    streams = [list(seq) for size in range(6) for seq in combinations(times, size)]
    for a, b in product(streams, repeat=2):
        pairs = pair_receipts(a, b, 2)
        assert all(i < u and j < v for (i, j), (u, v) in pairwise(pairs))
        gaps = [abs(a[i] - b[j]) for i, j in pairs]
        assert all(gap <= 2 * MS for gap in gaps)
        assert (len(pairs), sum(gaps)) == _oracle(a, b, 2 * MS)

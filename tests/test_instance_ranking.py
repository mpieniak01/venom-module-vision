import pytest

from venom_module_vision.instance_ranking import rank_pair

A = [0, 0, 10, 10]
B = [10, 0, 20, 10]
C = [0, 10, 10, 20]
ITEMS = [(0.8, A), (0.7, B), (0.65, C)]


def test_missing_pair_or_competitor():
    assert rank_pair([]) == rank_pair(ITEMS[:1]) == (None, None)
    assert rank_pair(ITEMS[:2]) == ((A, B), None)


def test_tie_breaks_by_input_order_without_claiming_confidence():
    assert rank_pair([(1, B), (1, C), (1, A)]) == ((B, C), 0.0)


def test_history_respects_both_permutations_and_can_be_disabled():
    for prior in [(A, C), [C, A]]:
        pair, gap = rank_pair(ITEMS, prior)
        assert pair == (A, C)
        assert gap == pytest.approx(0.05)
        assert rank_pair(ITEMS, prior, history=0) == rank_pair(ITEMS)


def test_overlap_penalizes_duplicate_support():
    items = [(0.8, A), (0.7, A), (0.65, B)]
    assert rank_pair(items)[0] == (A, A)
    pair, gap = rank_pair(items, overlap=0.25)
    assert pair == (A, B)
    assert gap == pytest.approx(0.1)


def test_two_gallery_slots_compete_independently_of_history():
    for a, b in [(1, 0), (0, 1)]:
        scores = [[a, b], [a, b], [b, a]]
        pair, gap = rank_pair(ITEMS, [A, B], appearance=scores, weight=0.2)
        assert pair == (A, C)
        assert gap == pytest.approx(0.05)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"history": float("nan")},
        {"overlap": float("inf")},
        {"prior": [A]},
        {"prior": [A, [0, 0, 0, 1]]},
        {"weight": 1.0},
        {"appearance": [[1, 0]]},
        {"appearance": [[1, 0], [1, 0], [1, float("nan")]]},
    ],
)
def test_invalid_context(kwargs):
    with pytest.raises(ValueError):
        rank_pair(ITEMS, **kwargs)


@pytest.mark.parametrize(
    "item", [(float("nan"), A), (0.8, [0, 0, 1]), (1, [0, 2, 1, 1])]
)
def test_invalid_proposal(item):
    with pytest.raises(ValueError):
        rank_pair([item])

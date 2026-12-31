import pytest

from venom_module_vision.instance_crop import crop_region, restore_boxes

PAIR = ([20, 12, 27, 21], [25, 16, 31, 24])


@pytest.mark.parametrize("age", [0, 1000])
def test_fresh_change_doubles_envelope_and_restores_coordinates(age):
    region = crop_region(64, 48, PAIR, age, True)
    assert region == (14, 6, 36, 30)
    items = [(0.8, [6, 6, 13, 15]), (0.7, [11, 10, 17, 18])]
    assert restore_boxes(items, region) == [(0.8, PAIR[0]), (0.7, PAIR[1])]
    assert items[0][1] == [6, 6, 13, 15]
    assert restore_boxes(items, None) == items
    assert restore_boxes([], region) == []


@pytest.mark.parametrize("age", [None, -1, 1000.01, float("nan"), float("inf")])
def test_invalid_or_stale_history_uses_full_frame(age):
    assert crop_region(64, 48, PAIR, age, True) is None


def test_no_change_uses_full_frame():
    assert crop_region(64, 48, PAIR, 0, False) is None


def test_edge_padding_shifts_and_caps():
    pair = [[0, 41, 5, 47], [3, 43, 9, 48]]
    assert crop_region(64, 48, pair, 5, True) == (0, 34, 18, 48)
    assert crop_region(12, 48, pair, 5, True) == (0, 34, 12, 48)
    assert crop_region(31, 24, [[0, 0, 4, 5], PAIR[1]], 5, True) is None


@pytest.mark.parametrize(
    "pair",
    [
        None,
        [],
        [PAIR[0]],
        [PAIR[0], [1, 2]],
        [PAIR[0], [True, 1, 2, 3]],
        [[-1, 0, 5, 5], PAIR[0]],
        [PAIR[0], [5, 1, 5, 5]],
        [PAIR[0], [1, 5, 2, 49]],
    ],
)
def test_invalid_pair_uses_full_frame(pair):
    assert crop_region(64, 48, pair, 1, True) is None

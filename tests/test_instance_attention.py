import cv2
import numpy as np
import pytest

from venom_module_vision.instance_attention import select_frames


def jpeg(value):
    return cv2.imencode(".jpg", np.full((48, 64), value, np.uint8))[1].tobytes()


def test_online_no_lookahead_and_reset():
    dark, light = jpeg(0), jpeg(255)
    source = iter([dark] * 4 + [light] * 6)
    picked = select_frames(source, length=10, budget=2, mode="online")
    first = next(picked)
    assert first.index == first.emitted_at == 4 and first.jpeg == light
    assert [x.index for x in picked] == [9]
    seen = []

    def stream():
        for i in range(12):
            seen.append(i)
            yield dark if i < 4 else light

    result = select_frames(stream(), length=12, budget=2, mode="online")
    assert next(result).index == 4 and seen == list(range(5))
    assert [x.index for x in result] == [11]


def test_peak_uneven_blocks_and_first_tie():
    dark, light = jpeg(0), jpeg(255)
    picks = list(
        select_frames([dark, light, dark, dark, dark], length=5, budget=2, mode="peak")
    )
    assert [(x.index, x.emitted_at, x.jpeg) for x in picks] == [
        (1, 2, light),
        (3, 4, dark),
    ]


@pytest.mark.parametrize("mode", ["online", "peak"])
def test_full_budget(mode):
    assert [
        x.index for x in select_frames([jpeg(1)] * 3, length=3, budget=3, mode=mode)
    ] == [0, 1, 2]


@pytest.mark.parametrize(
    "length,budget,mode,frames,error",
    [
        (1, True, "peak", [], "invalid_frame_budget"),
        (2, 3, "online", [], "invalid_frame_budget"),
        (1, 1, "auto", [], "invalid_selection_mode"),
        (1, 1, "peak", [], "short_frame_window"),
        (1, 1, "peak", [jpeg(0), None], "long_frame_window"),
        (1, 1, "online", [b""], "invalid_frame"),
        (1, 1, "peak", [b"invalid"], "invalid_frame"),
    ],
)
def test_bad_windows(length, budget, mode, frames, error):
    with pytest.raises(ValueError, match=error):
        list(select_frames(frames, length=length, budget=budget, mode=mode))


@pytest.mark.parametrize("mode", ["online", "peak"])
def test_change_signal_belongs_to_selected_frame(mode):
    dark, light = jpeg(0), jpeg(255)
    picks = select_frames([dark] * 4 + [light] * 6, length=10, budget=2, mode=mode)
    assert [frame.changed for frame in picks] == [True, False]
    picks = select_frames([dark] * 5 + [light] * 5, length=10, budget=1, mode=mode)
    assert [(frame.index, frame.changed) for frame in picks] == [(5, True)]

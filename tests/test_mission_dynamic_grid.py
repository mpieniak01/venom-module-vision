"""Image-space tests only. Floor labels are never physical clearance."""

import json

import cv2
import numpy as np
import pytest

from venom_module_vision.mission_dynamic_grid import _offset, update_grid

AREA = (48, 40, 268, 180)
SEED = (52, 44, 64, 56)
FREE = ["." * 11] * 7
LOST = ["?" * 11] * 7


@pytest.fixture
def base():
    rng = np.random.default_rng(42)
    image = rng.integers(30, 230, size=(220, 320, 3), dtype=np.uint8)
    image[40:180, 48:268] = (85, 130, 165)
    return image


def check(base, frame=None, previous=None):
    result = update_grid(base, base if frame is None else frame, AREA, SEED, previous)
    assert json.loads(json.dumps(result)) == result
    assert len(result["grid"]) == len(result["clear_streak"]) == 7
    assert all(len(s) == 11 for s in result["grid"] + result["clear_streak"])
    return result


def test_new_blocker_does_not_modify_reference_or_previous(base):
    original = base.copy()
    first = check(base)
    assert first["grid"] == FREE
    current = base.copy()
    current[80:100, 128:148] = (230, 65, 20)
    expected = FREE.copy()
    expected[2] = "....#......"
    blocked = check(base, current, first)
    assert blocked["status"] == "tracking" and blocked["grid"] == expected
    assert first["grid"] == FREE and np.array_equal(base, original)
    for count in (1, 2):
        blocked = check(base, previous=blocked)
        assert blocked["grid"] == expected and blocked["clear_streak"][2][4] == str(
            count
        )
    assert check(base, previous=blocked)["grid"] == FREE


def test_repeated_obstruction_and_uncertain_frame_reset_the_clock(base):
    wire = base.copy()
    wire[73, 48:268] = 15
    state = check(base, wire)
    assert state["grid"][1] == "#" * 11
    state = check(base, previous=state)
    state = check(base, wire, state)
    assert state["clear_streak"][1] == "0" * 11
    state = check(base, previous=state)
    dim = base.copy()
    dim[73, 48:268] += 15
    state = check(base, dim, state)
    assert state["clear_streak"][1] == "0" * 11
    assert state["grid"][1] == "#" * 11
    assert check(base, dim)["grid"][1] == "?" * 11


def test_reference_mismatch_and_changed_seed_do_not_grant_free_cells(base):
    base[100:120, 88:108] = (20, 40, 230)
    state = check(base)
    assert state["grid"][3] == "..?........"
    current = base.copy()
    current[44:56, 52:64] = 0
    assert check(base, current, state)["grid"][0] == "#.........."


def test_remainder_pixels_and_isolated_noise(base):
    frame = base.copy()
    frame[44, 54] = 255
    frame[176:179, 266] = 0
    result = update_grid(base, frame, (48, 40, 267, 179), SEED)
    assert result["grid"] == [*FREE[:-1], "..........#"]


@pytest.mark.parametrize("dx,dy", [(2, 0), (-8, 7), (0, 14)])
def test_view_change_rejects_all_cells_and_recovery_takes_three_frames(base, dx, dy):
    shifted = np.roll(base, (dy, dx), axis=(0, 1))
    state = check(base, shifted, check(base))
    assert state["status"] == "view_changed" and state["grid"] == LOST
    for _ in range(2):
        state = check(base, previous=state)
        assert state["grid"] == LOST
    assert check(base, previous=state)["grid"] == FREE


@pytest.mark.parametrize(
    "failure",
    [
        "blur",
        "covered",
        "black_patch",
        "overexposed",
        "no_texture",
        "sparse",
        "full_frame",
    ],
)
def test_failed_background_and_exposure_always_unknown(base, failure):
    current = base.copy()
    area = AREA
    if failure == "blur":
        current = cv2.GaussianBlur(current, (13, 13), 5)
    elif failure == "covered":
        current[:] = 0
    elif failure == "black_patch":
        current[40:180, 48:268] = 0
    elif failure == "overexposed":
        current[40:180, 48:268] = 255
    elif failure == "full_frame":
        area = (0, 0, 320, 220)
    else:
        current[:] = 120
        if failure == "sparse":
            current[:40, :40] = base[:40, :40]
        base = current.copy()
    result = update_grid(base, current, area, SEED)
    assert result["grid"] == LOST and result["status"] == "unknown"
    assert result["clear_streak"] == ["0" * 11] * 7


@pytest.mark.parametrize("mixed", [False, True])
def test_unusable_operator_sample(base, mixed):
    base[44:56, 52:64] = 0
    if mixed:
        base[44:50, 52:64] = 230
    state = check(base)
    assert state["grid"] == LOST and state["reason"] == "invalid_floor_sample"


@pytest.mark.parametrize("change", ["area", "seed", "reference"])
def test_history_is_specific_to_reference_and_selection(base, change):
    previous = check(base)
    if change == "reference":
        base[0, 0] = 0
    area = (49, 40, 268, 180) if change == "area" else AREA
    seed = (53, 44, 64, 56) if change == "seed" else SEED
    state = update_grid(base, base, area, seed, previous)
    assert state["reason"] == "reference_changed" and state["grid"] == LOST
    assert state["reference_id"] != previous["reference_id"]


@pytest.mark.parametrize(
    "area,seed,reason",
    [
        ((0, 0, 87, 56), SEED, "invalid_area"),
        ((0, 0, 88, 55), SEED, "invalid_area"),
        ((0, 0, 321, 100), SEED, "invalid_area"),
        (AREA, (52, 44, 60, 51), "invalid_seed"),
        (AREA, (47, 44, 64, 56), "invalid_seed"),
        (AREA, (52, 44, 64, 181), "invalid_seed"),
        (AREA, (False, 44, 64, 56), "invalid_seed"),
        (AREA, None, "invalid_seed"),
    ],
)
def test_rectangles(base, area, seed, reason):
    with pytest.raises(ValueError, match=reason):
        update_grid(base, base, area, seed)


def test_wrong_frame_size_shape_type(base):
    for frame in [None, base[:100], base[:, :, 0], base.astype(float), base[:95, :127]]:
        with pytest.raises(ValueError, match="invalid_frame"):
            check(base, frame if frame is not None else -1)


@pytest.mark.parametrize(
    "patch",
    [
        dict(grid=[]),
        dict(clear_streak=["4" * 11] * 7),
        dict(status="unknown"),
        dict(status="foo"),
        dict(reference_id="abc"),
        dict(clear_streak=["1" * 11] * 7),
    ],
)
def test_untrusted_previous_rejected(base, patch):
    with pytest.raises(ValueError, match="invalid_previous"):
        check(base, previous=check(base) | patch)


def test_textured_floor_distinguishes_fine_noise_from_sustained_changes(base):
    y, x = np.indices((140, 220))
    pattern = (x + y) % 2
    base[40:180, 48:268] = (120 + pattern * 34)[:, :, None]
    current = base.copy()
    # Contrast loss attenuates the weave by 16 levels at every pixel,
    # leaving the average unchanged.
    current[40:180, 48:268] = (136 + pattern * 2)[:, :, None]
    assert check(base, current)["grid"] == FREE
    # Compare local means as well as raw pixels. Both patches preserve
    # the weave, but one is now slightly lighter and the other darker.
    current = base.copy()
    current[63:77, 71:85] += 18
    current[63:77, 91:105] -= 29
    current[85, 110:126] = 50
    result = check(base, current)
    assert result["grid"][1] == ".?#........"
    assert result["grid"][2] == "...#......."


def test_minimum_dimensions_accept_contrasting_background():
    ref = np.random.default_rng(38).integers(60, 200, size=(96, 128, 3), dtype=np.uint8)
    ref[20:76, 20:108] = 180
    state = update_grid(ref, ref, (20, 20, 108, 76), (20, 20, 28, 28))
    assert state["grid"] == FREE


def test_low_contrast_anchors_or_large_exposure_jump_are_insufficient(base):
    weak = 120 + base // 32
    assert check(weak)["reason"] == "insufficient_background"
    # Same corners, but an exposure jump invalidates the sampled colours.
    result = check(base, base + 25)
    assert result["reason"] == "background_lost" and result["grid"] == LOST


def _preview_frame(base, shift):
    # Simulate different white balance and quantization from the same
    # camera. Keep the fixture and all compression buffers in memory.
    frame = np.clip(base.astype(np.int16) + shift, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def test_preview_compression_and_white_balance_do_not_flicker_or_hide_wire():
    rng = np.random.default_rng(42)
    base = rng.integers(40, 210, size=(360, 640, 3), dtype=np.uint8)
    base[180:340, 140:415] = 170 + rng.integers(
        0, 20, size=(160, 275, 1), dtype=np.uint8
    )
    area = (224, 228, 323, 291)
    seed = (236, 240, 272, 264)
    ref = _preview_frame(base, (0, 0, 0))
    previous = None
    for shift in [(0, 0, 0), (-18, -12, -6), (-25, -8, 2), (13, 1, 6)]:
        frame = _preview_frame(base, shift)
        state = update_grid(ref, frame, area, seed, previous)
        assert state["status"] == "tracking"
        assert state["grid"] == FREE
        frame[259, 224:323] = 35
        blocked = update_grid(ref, frame, area, seed, previous)
        assert blocked["grid"][3] == "#" * 11
        previous = state


@pytest.mark.parametrize("full", [False, True])
def test_local_colour_change_cannot_be_cancelled_by_exposure_correction(base, full):
    current = base.copy()
    # Entire seed and most or all of the area change, but outside it the
    # background is stable. The operator's sample must remain immutable.
    end = 268 if full else 248
    current[40:180, 48:end, 2] -= 40
    state = check(base, current)
    expected = "#" * 11 if full else "#" * 10 + "."
    assert state["grid"] == [expected] * 7


def test_large_cast_is_not_silently_removed(base):
    current = base.copy()
    current[:, :, 0] = np.maximum(0, base[:, :, 0].astype(int) - 65)
    assert check(base, current)["grid"] == ["#" * 11] * 7


def test_compensation_requires_an_independent_surrounding_strip(base):
    assert np.array_equal(_offset(base, base + 15, (0, 0, 320, 220)), [0, 0, 0])

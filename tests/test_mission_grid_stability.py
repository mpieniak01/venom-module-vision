"""Preserve obstacle and data-loss semantics when colour response varies."""

import numpy as np
import pytest

from venom_module_vision.mission_dynamic_grid import update_grid


AREA = (144, 104, 276, 174)
SEED = (158, 118, 184, 148)
FLOOR = np.s_[104:174, 144:276]
NEAR = np.s_[90:190, 132:288]
FAR = np.s_[200:254, 316:390]
UNKNOWN = ["?" * 11] * 7
SIMILAR = ["." * 11] * 7


def scene(near=True, far=True):
    rng = np.random.default_rng(108)
    base = rng.integers(48, 142, size=(272, 412, 3), dtype=np.uint8)
    for patch in [NEAR if near else FLOOR] + ([FAR] if far else []):
        base[patch] = rng.integers(
            170, 191, size=base[patch].shape[:2] + (1,), dtype=np.uint8
        )
    return base


def cast(base, blue=-44):
    current = base.copy()
    # Dark surroundings react less to white balance than the light rug.
    light = base[:, :, 0] >= 170
    current[light] = base[light] + np.array([blue, -15, -4])
    current[~light] = base[~light] + np.array([int(blue * 0.45), -7, -3])
    return current


def update(base, frame, state=None):
    return update_grid(base, frame, AREA, SEED, state)


def test_supported_cast_stays_stable_across_exposures():
    base = scene()
    state = update(base, base)
    for blue in (-30, -44, -48, -32, 0, -36):
        state = update(base, cast(base, blue), state)
        assert state["status"] == "tracking"
        assert state["grid"] == SIMILAR


@pytest.mark.parametrize(
    "missing",
    [
        "near",
        "far",
        "remote_disagrees",
        "local",
        "excess",
        "uniform",
        "strip",
        "inconsistent",
        "estimate",
    ],
)
def test_local_or_unsupported_change_cannot_claim_floor(missing):
    base = scene(near=missing != "near", far=missing != "far")
    frame = cast(base, -49 if missing == "excess" else -45)
    if missing == "remote_disagrees":
        frame[FAR] = base[FAR]
    elif missing == "local":
        frame[NEAR] = base[NEAR]
        frame[FLOOR] = base[FLOOR] - [45, 15, 4]
    elif missing == "strip":
        frame[base[:, :, 0] < 170] = base[base[:, :, 0] < 170]
    elif missing == "inconsistent":
        frame[90:104, 132:235] = base[90:104, 132:235]
        frame[174:190, 132:235] = base[174:190, 132:235]
    elif missing == "uniform":
        frame = base.copy()
        frame[:, :, 0] -= 45
    elif missing == "estimate":
        frame[NEAR] = base[NEAR] - [49, 15, 4]
        frame[FLOOR] = base[FLOOR] - [45, 15, 4]
    assert update(base, frame)["grid"] == ["#" * 11] * 7


def test_new_wire_and_contrast_change_revoke_and_require_clean_recovery():
    base = scene()
    frame = cast(base)
    state = update(base, frame)
    assert state["grid"] == SIMILAR
    changed = frame.copy()
    changed[129, 144:276] = 15
    changed[148:152, 195:201] -= 18
    state = update(base, changed, state)
    assert state["grid"][2] == "#" * 11
    assert state["grid"][4][4] == "?"
    for _ in range(2):
        state = update(base, frame, state)
        assert state["grid"][2] == "#" * 11
        assert state["grid"][4][4] == "?"
    assert update(base, frame, state)["grid"] == SIMILAR


@pytest.mark.parametrize("fault", ["moved", "black", "white", "missing"])
def test_cast_cannot_mask_loss_of_background_or_patch(fault):
    base = scene()
    frame = cast(base)
    if fault == "moved":
        frame = np.roll(frame, 5, axis=1)
    elif fault == "missing":
        frame[:] = 0
    else:
        frame[FLOOR] = 255 if fault == "white" else 0
    state = update(base, frame, update(base, base))
    assert state["status"] == ("view_changed" if fault == "moved" else "unknown")
    assert state["grid"] == UNKNOWN
    assert state["clear_streak"] == ["0" * 11] * 7

"""Rectify simultaneous full-field Quest camera frames using Camera2 poses."""

import cv2
import numpy as np

from .calibration import Camera, Rig, _stereo_maps
from .frames import Frame
from .sources import Camera2Lens, Camera2Pair, Packet


def _rotation(lens: Camera2Lens):
    # CameraCharacteristics.LENS_POSE_ROTATION maps device axes to optical axes.
    q = np.asarray(lens.rotation)
    x, y, z, w = q / np.linalg.norm(q)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew)


def _camera(lens, width, height):
    if width * lens.height != height * lens.width:
        raise ValueError("camera2_cropped_frame")
    scale = width / lens.width
    fx, fy, cx, cy, _ = lens.intrinsics
    return Camera(
        width=width,
        height=height,
        fx=fx * scale,
        fy=fy * scale,
        cx=(cx + 0.5) * scale - 0.5,
        cy=(cy + 0.5) * scale - 0.5,
    )


def rig(pair: Camera2Pair, width: int, height: int) -> Rig:
    a, b = pair.left, pair.right
    r1, r2 = _rotation(a), _rotation(b)
    r = r2 @ r1.T
    t = r2 @ (np.array(a.translation) - np.array(b.translation))
    if not (0.03 < -t[0] < 0.1 and np.linalg.norm(t[1:]) < 0.01 and np.trace(r) > 2.95):
        raise ValueError("camera2_inconsistent_pose")
    return Rig(
        kind="stereo",
        first=_camera(a, width, height),
        second=_camera(b, width, height),
        rotation=tuple(map(tuple, r)),
        translation_m=tuple(t),
    )


def validate_profile(packet: Packet, frame: Frame, profile: str):
    expected = int(profile.rsplit("_", 1)[1])
    if frame.rgb.shape[:2] != (expected, expected):
        raise ValueError("quest_profile_size_mismatch")
    stereo = profile.startswith("stereo_")
    if (
        stereo != bool(packet.camera2)
        or stereo != bool(packet.right)
        or packet.calibration is not None
    ):
        raise ValueError("quest_profile_stream_mismatch")
    if stereo:
        rig(packet.camera2, expected, expected)


def _quality(left, right):
    detector = cv2.ORB_create(nfeatures=650)
    ka, a = detector.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), None)
    kb, b = detector.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_RGB2GRAY), None)
    if a is None or b is None or len(b) < 2:
        return 0, None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a, b, k=2)
    offsets = np.asarray(
        [
            np.subtract(ka[m.queryIdx].pt, kb[m.trainIdx].pt)
            for m, n in pairs
            if m.distance < n.distance * 0.75
        ]
    )
    if len(offsets) < 12:
        return len(offsets), None
    good = offsets[(offsets[:, 0] > 0) & (offsets[:, 0] < left.shape[1] * 0.25)]
    if len(good) < max(12, 0.6 * len(offsets)):
        return len(good), None
    return len(good), float(np.median(np.abs(good[:, 1])))


def rectify(frame: Frame, pair: Camera2Pair, skew_ms: float) -> dict:
    height, width = frame.rgb.shape[:2]
    profile = rig(pair, width, height)
    a, b, calibration = _stereo_maps(profile)
    frame.rgb = cv2.remap(frame.rgb, *a, cv2.INTER_LINEAR)
    frame.right = cv2.remap(frame.right, *b, cv2.INTER_LINEAR)
    count, error = _quality(frame.rgb, frame.right)
    valid = error is not None and error <= 1.5 and skew_ms <= 5
    if valid:
        frame.calibration = calibration
    return {
        "stereo_matches": count,
        "stereo_vertical_px": error,
        "stereo_baseline_m": round(calibration.baseline_m, 6),
        "stereo_valid": valid,
    }

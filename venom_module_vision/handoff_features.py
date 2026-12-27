"""Experimental appearance evidence from pre-enrolled crops and local detections."""

from dataclasses import dataclass

import cv2
import numpy as np

MIN_PLAUSIBLE_APPEARANCE = 0.7


def _tight_crop(rgb: np.ndarray, bbox) -> np.ndarray:
    x, y, right, bottom = bbox
    h, w = rgb.shape[:2]
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        raise ValueError("invalid candidate rectangle")
    if min(right - x, bottom - y) < 24:
        raise ValueError("candidate too small")
    return rgb[y:bottom, x:right]


def _hist(rgb):
    histogram = cv2.calcHist([rgb], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
    return cv2.normalize(histogram, None, norm_type=cv2.NORM_L1)


def _gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _textured(patch):
    return patch.std() >= 12 and cv2.Canny(patch, 40, 100).mean() >= 4


@dataclass(frozen=True)
class Reference:
    """Pre-loss appearance and a distinctive, textured local patch."""

    label: str
    histogram: np.ndarray
    patch: np.ndarray

    @classmethod
    def enroll(cls, *, label: str, rgb: np.ndarray, bbox, distinguishing_bbox):
        crop = _tight_crop(rgb, bbox)
        patch = _gray(_tight_crop(crop, distinguishing_bbox))
        if not _textured(patch):
            raise ValueError("distinguishing patch lacks texture")
        histogram = _hist(crop)
        for array in (histogram, patch):
            array.setflags(write=False)
        return cls(label, histogram, patch)


def _matching_patch(gray, patch):
    scores = []
    for scale in (0.8, 1.0, 1.25):
        w, h = (round(dim * scale) for dim in (patch.shape[1], patch.shape[0]))
        if w > gray.shape[1] or h > gray.shape[0]:
            continue
        template = cv2.resize(patch, (w, h))
        # Downsampling can erase the pattern. OpenCV reports a perfect
        # normalized coefficient for a constant template against any crop.
        if not _textured(template):
            continue
        matches = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(matches)
        if gray[y : y + h, x : x + w].std() >= 12:
            scores.append(best)
    return float(np.clip(max(scores, default=0.0), 0, 1))


def candidate_features(rgb: np.ndarray, objects: list[dict], reference: Reference):
    """Return one candidate and metadata, using only the currently available frame.

    Caller supplies all local detections. If a target-class crop cannot be
    evaluated, leave the frame unqualified instead of hiding a competitor.
    """
    if len(objects) > 64:
        raise ValueError("too many detector objects")
    rows = []
    for obj in objects:
        if obj["label"] != reference.label:
            continue
        try:
            crop = _tight_crop(rgb, obj["bbox"])
        except ValueError:
            return None, {}
        appearance = 1 - cv2.compareHist(
            reference.histogram, _hist(crop), cv2.HISTCMP_BHATTACHARYYA
        )
        match = _matching_patch(_gray(crop), reference.patch)
        rows.append((float(np.clip(appearance, 0, 1)), match, obj))
    if not rows:
        return None, {}
    rows.sort(key=lambda row: (row[0], row[1]), reverse=True)
    appearance, distinguishing, obj = rows[0]
    features = {
        "candidate_count": float(
            sum(score >= MIN_PLAUSIBLE_APPEARANCE for score, _, _ in rows)
        ),
        "appearance_match": appearance,
        "distinguishing_match": distinguishing,
        "competitor_match": max((row[0] for row in rows[1:]), default=0.0),
        "continuity": 0.0,
    }
    return obj, features


def enrich_observation(rgb, observation, reason, table, objects, reference):
    """Bind detector-derived zone, track and features to a V04-qualified frame."""
    result = dict(observation)
    result.update(track_id=None, zone=None, features={})
    # uncertain_zone means the calibration checks succeeded but no point
    # was given (or its projection was uncertain). Use detector geometry.
    if reason not in ("ok", "uncertain_zone"):
        return result
    candidate, features = candidate_features(rgb, objects, reference)
    if candidate is None or candidate.get("track_id") is None:
        return result
    # The neutral mask can also suppress the apparent score of a competitor.
    u, v, w, h = table.marker_xywh
    for obj in objects:
        if obj["label"] == reference.label:
            x, y, right, bottom = obj["bbox"]
            if x < u + w and u < right and y < v + h and v < bottom:
                return result
    x, _y, right, bottom = candidate["bbox"]
    # Ground contact on the plane; the full bottom edge must fit a zone.
    # Include the half-pixel extent of both endpoints. Rounding a projected
    # centre at an exact margin must not turn it into a confident match.
    zones = {
        table.zone((px, py))
        for px in (x - 0.5, right - 0.5)
        for py in (bottom - 1.5, bottom - 0.5)
    }
    zone = zones.pop() if len(zones) == 1 else None
    result.update(track_id=str(candidate["track_id"]), zone=zone, features=features)
    return result


class TrackedCandidates:
    """One local segmentation/tracker instance per replay stream."""

    def __init__(self, *, device=None):
        from .inference import Engine
        from .motion import Tracker

        self.engine = Engine(device)
        self.tracker = Tracker()
        self._previous = None

    def __call__(self, rgb, native):
        # A caller may replay each camera separately with a shared provider.
        # Never pass another stream's frame to the existing tracker.
        if self._previous is not None and not native.follows(self._previous):
            raise ValueError("candidate_stream_changed")
        result = self.engine.analyze(rgb, "segformer")
        # The tracker only compares local times. No cross-clock identity.
        tracks = self.tracker.update(
            rgb,
            result["objects"],
            sequence=native.sequence,
            captured_ms=native.source_ms,
        )
        self._previous = native
        return tracks["objects"]

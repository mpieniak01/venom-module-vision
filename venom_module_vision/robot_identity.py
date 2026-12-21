"""Local, opt-in visual references. Scores are similarities, not probabilities."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

_LABELS = ("loona", "rider-pi")


def _path(label: str) -> Path:
    if label not in _LABELS:
        raise ValueError("Unsupported robot")
    root = os.getenv("VISION_ROBOT_DIR") or "~/.local/share/venom/vision/robots"
    return Path(root).expanduser() / f"{label}.png"


def _valid(template: np.ndarray) -> bool:
    return (
        24 <= min(template.shape)
        and max(template.shape) <= 512
        and template.std() >= 7
        and cv2.Canny(template, 32, 80).mean() >= 2
    )


def save_reference(label: str, rgb: np.ndarray, bbox: list[int]) -> Path:
    """Atomically enroll one tight crop. Only call from a trusted local tool."""
    path = _path(label)
    x, y, right, bottom = bbox
    h, w = rgb.shape[:2]
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        raise ValueError("Invalid reference rectangle")
    template = cv2.cvtColor(rgb[y:bottom, x:right], cv2.COLOR_RGB2GRAY)
    if template.dtype != np.uint8 or not _valid(template):
        raise ValueError("Use a textured, well-lit crop of 24–512 pixels per side")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = cv2.imencode(".png", template)[1].tobytes()
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(data)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return path


def _match(gray: np.ndarray, template: np.ndarray, label: str) -> dict | None:
    candidates = []
    for scale in (1, 0.9, 1.1, 0.8, 1.25):
        h, w = (round(dim * scale) for dim in template.shape)
        if h > gray.shape[0] or w > gray.shape[1]:
            continue
        patch = cv2.resize(template, (w, h))
        scores = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
        # Two separate peaks of similar strength make identity ambiguous.
        for _ in range(2):
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score < 0.74:
                break
            candidates.append((score, x, y, w, h))
            scores[
                max(y - h // 2, 0) : y + h // 2 + 1, max(x - w // 2, 0) : x + w // 2 + 1
            ] = -1
    if not candidates:
        return None
    score, x, y, w, h = max(candidates)
    if score < 0.79 or any(
        score - s < 0.05 and (abs(i - x) > w // 2 or abs(j - y) > h // 2)
        for s, i, j, _, _ in candidates
    ):
        return None
    if gray[y : y + h, x : x + w].std() < 5:
        return None
    return {"label": label, "score": round(score, 4), "bbox": [x, y, x + w, y + h]}


def detect_robots(rgb: np.ndarray) -> list[dict]:
    """Match one view per known robot. Missing/invalid local references are inert."""
    matches = []
    gray = None
    for label in _LABELS:
        path = _path(label)
        if not path.is_file():
            continue
        template = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if template is None or not _valid(template):
            continue
        if gray is None:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if hit := _match(gray, template, label):
            matches.append(hit)
    if len(matches) == 2:
        # Don't assign two robot identities to the same patch.
        x, y, r, b = matches[0]["bbox"]
        i, j, u, v = matches[1]["bbox"]
        overlap = max(0, min(r, u) - max(x, i)) * max(0, min(b, v) - max(y, j))
        if overlap > min((r - x) * (b - y), (u - i) * (v - j)) / 2:
            return []
    return matches

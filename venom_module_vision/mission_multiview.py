"""Appearance matching against independently selected views, without self-enrolment."""

from itertools import combinations

import numpy as np

from .mission_recognition import recognize

View = tuple[np.ndarray, tuple[int, int, int, int]]


def _overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = sum((x[2] - x[0]) * (x[3] - x[1]) for x in (a, b)) - intersection
    return intersection / union


def recognize_views(views: list[View], current: np.ndarray) -> dict:
    """One clear location may win even if other viewpoints are not visible.

    Never break a spatial tie by picking the highest score. Correlated images
    from adjacent frames do not count as independent confidence votes.
    """
    if not 1 <= len(views) <= 3:
        raise ValueError("invalid_view_count")
    results = [recognize(image, current, bbox) for image, bbox in views]
    hits = [(i, r) for i, r in enumerate(results) if r["status"] == "matched"]
    unclear = [r for r in results if r["status"] == "ambiguous"]
    if unclear:
        return {**max(unclear, key=lambda r: r["score"]), "view_index": None}
    if not hits:
        best = max(results, key=lambda r: (r["status"] == "lost", r["score"]))
        return {**best, "view_index": None}
    index, best = max(hits, key=lambda item: item[1]["score"])
    if any(
        _overlap(a["bbox"], b["bbox"]) < 0.4 for (_, a), (_, b) in combinations(hits, 2)
    ):
        return dict(
            status="ambiguous",
            reason="conflicting_views",
            score=best["score"],
            bbox=None,
            view_index=None,
        )
    return {**best, "view_index": index}

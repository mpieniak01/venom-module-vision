"""Offline diagnostic for two simultaneous queries and two gallery identities."""

import math
from collections.abc import Sequence
from numbers import Real

import numpy as np


def _finite(value: object) -> bool:
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    )


def resolve_pair(
    scores: Sequence[Sequence[float | None]] | np.ndarray | None,
    *,
    threshold: float,
    margin: float,
) -> tuple[int, int] | None:
    """Return one gallery index per query only for two reciprocal matches.

    Both scores and gaps must reach the operating point. As in match_identity,
    thresholds above the attainable maxima disable acceptance. Missing evidence
    (None) or a tie anywhere relevant to the assignment causes abstention.
    """
    if not _finite(threshold) or threshold < -1 or not _finite(margin) or margin < 0:
        raise ValueError("invalid_operating_point")
    if scores is None:
        return None
    matrix = np.asarray(scores, dtype=object)
    if matrix.shape != (2, 2):
        raise ValueError("expected_two_queries_and_two_identities")
    for value in matrix.flat:
        if value is not None and (not _finite(value) or not -1 <= value <= 1):
            raise ValueError("invalid_cosine")
    if any(value is None for value in matrix.flat):
        return None

    # Each selected cell competes with both unselected cells, one in its
    # row and one in its column. The weakest selected cell must beat both.
    (a, b), (c, d) = matrix
    for assignment, weaker, rival in (
        ((0, 1), min(a, d), max(b, c)),
        ((1, 0), min(b, c), max(a, d)),
    ):
        if weaker >= threshold and weaker > rival and weaker - rival >= margin:
            return assignment
    return None


def compare_pair(
    queries: Sequence[np.ndarray | None],
    gallery: Sequence[Sequence[np.ndarray]],
    *,
    threshold: float,
    margin: float,
) -> tuple[int, int] | None:
    """Compare two DINO descriptors against ordered banks of gallery views.

    Require exactly two candidates. The caller must handle region selection
    and cannot infer a missing identity by eliminating its neighbour.
    """
    from .instance_embeddings import match_identity

    if len(gallery) != 2 or any(not len(bank) for bank in gallery):
        raise ValueError("expected_two_nonempty_banks")
    views = [(str(i), v) for i, bank in enumerate(gallery) for v in bank]
    if len(queries) != 2:
        return resolve_pair(None, threshold=threshold, margin=margin)
    scores = []
    for query in queries:
        match = match_identity(query, views, threshold=threshold, margin=margin)
        ranked = dict(match.ranked)
        scores.append([ranked.get("0"), ranked.get("1")])
    return resolve_pair(scores, threshold=threshold, margin=margin)


def shortlist_pair(
    scores: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[int, int] | None:
    """Select two distinct candidate indices for offline inspection, not ID.

    Columns are similarities to the two galleries. Maximize the joint
    score, ignoring assignment order. Abstain on ties between different
    subsets. Candidates should already be deduplicated by the detector.
    """
    matrix = np.asarray(scores, dtype=object)
    if matrix.shape == (0,):
        return None
    if matrix.ndim != 2 or matrix.shape[1] != 2:
        raise ValueError("expected_two_gallery_columns")
    if any(not _finite(x) or not -1 <= x <= 1 for x in matrix.flat):
        raise ValueError("invalid_cosine")
    if len(matrix) < 2:
        return None

    # At most one index is occupied by the other column. Keep a third
    # candidate to expose ties at the cutoff, even for large inputs.
    from heapq import nlargest

    left, right = (
        nlargest(3, range(len(column)), key=column.__getitem__) for column in matrix.T
    )
    best = -math.inf
    winners = set()
    for i in left:
        for j in right:
            if i == j:
                continue
            score = float(matrix[i, 0]) + float(matrix[j, 1])
            if score > best:
                best = score
                winners.clear()
            if score == best:
                winners.add((min(i, j), max(i, j)))
    return winners.pop() if len(winners) == 1 else None

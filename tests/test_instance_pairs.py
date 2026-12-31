import numpy as np
import pytest

from venom_module_vision.instance_pairs import resolve_pair


def test_order_independent_of_query_and_gallery_permutations():
    scores = np.array([[0.75, 0.5], [0.25, 1.0]], dtype=np.float32)
    for rows in (1, -1):
        for columns in (1, -1):
            result = resolve_pair(
                scores[::rows, ::columns], threshold=0.75, margin=0.25
            )
            assert result == ((0, 1) if rows == columns else (1, 0))


@pytest.mark.parametrize(
    "scores",
    [
        None,
        [[1, None], [0, 1]],
        [[1, 1], [0, 1]],
        [[1, 0], [1, 1]],
        [[1, 0.8], [0.1, 0.7]],
        [[1, 0.1], [0.8, 0.7]],
    ],
)
def test_missing_or_conflicting_evidence(scores):
    assert resolve_pair(scores, threshold=0.5, margin=0) is None


@pytest.mark.parametrize(
    ("threshold", "margin"), [(0.8, 0), (0.5, 0.26), (1.01, 0), (-1, 2.01)]
)
def test_weakest_match_and_both_directions_must_pass(threshold, margin):
    scores = np.array([[1, 0.5], [0, 0.75]])
    for orientation in (scores, scores.T):
        assert resolve_pair(orientation, threshold=threshold, margin=margin) is None


@pytest.mark.parametrize("scores", [[], [[0, 1]], [[0], [1]], [1, 0, 0, 1]])
def test_wrong_shape(scores):
    with pytest.raises(ValueError, match="expected_two"):
        resolve_pair(scores, threshold=0.5, margin=0)


@pytest.mark.parametrize("bad", [True, "1", np.nan, np.inf, -1.1, 1.1, 1j])
def test_bad_cosine_even_if_other_evidence_missing(bad):
    with pytest.raises(ValueError, match="invalid_cosine"):
        resolve_pair([[None, bad], [0, 1]], threshold=0.5, margin=0)


@pytest.mark.parametrize(
    ("threshold", "margin"), [(-2, 0), (0, -0.1), (np.nan, 0), (0, np.inf), (True, 0)]
)
def test_invalid_operating_point(threshold, margin):
    with pytest.raises(ValueError, match="invalid_operating_point"):
        resolve_pair(None, threshold=threshold, margin=margin)


def test_compare_multiview_pair():
    from venom_module_vision.instance_pairs import compare_pair

    a, b, c = np.eye(384)[:3]
    gallery = [[a, b], [c]]

    def decide(*queries):
        return compare_pair(queries, gallery, threshold=0.85, margin=0.15)

    assert decide(c, b) == (1, 0)
    assert decide(a, c) == (0, 1)
    for queries in [(a, b), (a, a), (None, b), (a,), (a, b, c)]:
        assert decide(*queries) is None
    with pytest.raises(ValueError):
        compare_pair([a, b], [[a], []], threshold=0, margin=0)


@pytest.mark.parametrize(
    "scores", [[[0]], [1, 2], [[0, True]], [[float("nan"), 1]], [[-2, 1]]]
)
def test_shortlist_rejects_bad_scores(scores):
    from venom_module_vision.instance_pairs import shortlist_pair

    with pytest.raises(ValueError):
        shortlist_pair(scores)


def test_shortlist_matches_exhaustive_search_with_ties():
    from itertools import permutations

    from venom_module_vision.instance_pairs import shortlist_pair

    assert shortlist_pair([]) is None
    assert shortlist_pair([[1, 0]]) is None
    assert shortlist_pair([[0, 0], [0, 0]]) == (0, 1)
    rng = np.random.default_rng(42)
    for n in range(2, 12):
        for _ in range(40):
            scores = rng.integers(-2, 3, (n, 2)) / 2
            ranked = {
                (i, j): scores[i, 0] + scores[j, 1]
                for i, j in permutations(range(n), 2)
            }
            best = max(ranked.values())
            pairs = {
                tuple(sorted(key)) for key, value in ranked.items() if value == best
            }
            assert shortlist_pair(scores) == (pairs.pop() if len(pairs) == 1 else None)

"""Offline inference budgets for score-ordered detector proposals."""

from collections.abc import Callable, Sequence
from typing import Literal, TypeVar

from .instance_ranking import Box, Pair, rank_pair

Vector = TypeVar("Vector")
Decision = TypeVar("Decision")
Proposal = tuple[float, Box]


def infer_pair(
    items: Sequence[Proposal],
    prior: Sequence[Box] | None,
    *,
    limit: Literal["base"] | int | None,
    embed: Callable[[Box], Vector] | None = None,
    embed_batch: Callable[[list[Box]], Sequence[Vector]] | None = None,
    rerank: Callable[[list[Proposal], Sequence[Box] | None, list[Vector]], Pair | None],
    identify: Callable[[Pair, list[Vector]], Decision],
) -> tuple[Pair | None, Decision | None, int]:
    """Return localization, identity decision and number of vectors computed.

    Supply exactly one encoder. The batch encoder must return one vector
    per box in input order, including repeated boxes.

    Base ranks all proposals before embedding its pair. Otherwise embed the
    first limit proposals (None means all). Return the box objects passed to the reranker.
    Repeated references get distinct handles, then map back to original boxes.
    """
    if (embed is None) == (embed_batch is None):
        raise ValueError("expected_one_encoder")

    def encode(boxes: list[Box]) -> list[Vector]:
        if embed is not None:
            return [embed(box) for box in boxes]
        assert embed_batch is not None
        expected = len(boxes)
        vectors = list(embed_batch(boxes))
        if len(vectors) != expected:
            raise ValueError("invalid_batch_size")
        return vectors

    if limit == "base":
        pair, _ = rank_pair(items, prior)
        if pair is None:
            return None, None, 0
        return pair, identify(pair, encode(list(pair))), 2

    if limit is not None and (type(limit) is not int or limit < 2):
        raise ValueError("invalid_proposal_limit")
    if len(items) < 2:
        return None, None, 0
    subset = list(items[:limit])
    vectors = encode([box for _, box in subset])
    handles = []
    indices = {}
    for index, (score, box) in enumerate(subset):
        handle = list(box) if id(box) in indices else box
        handles.append((score, handle))
        indices[id(handle)] = index
    pair = rerank(handles, prior, vectors)
    if pair is None:
        return None, None, len(vectors)

    try:
        left, right = (indices[id(target)] for target in pair)
    except KeyError:
        raise ValueError("pair_outside_shortlist") from None
    if left == right:
        raise ValueError("pair_outside_shortlist")
    original = subset[left][1], subset[right][1]
    return original, identify(original, [vectors[left], vectors[right]]), len(vectors)

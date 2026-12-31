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
    first limit proposals (None means all). The reranker returns original
    box objects, so equal coordinates need not imply identical proposals.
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
    pair = rerank(subset, prior, vectors)
    if pair is None:
        return None, None, len(vectors)

    selected = []
    used = set()
    for target in pair:
        for index, (_, box) in enumerate(subset):
            if box is target and index not in used:
                selected.append(vectors[index])
                used.add(index)
                break
        else:
            raise ValueError("pair_outside_shortlist")
    return pair, identify(pair, selected), len(vectors)

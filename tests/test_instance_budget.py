import pytest

from venom_module_vision.instance_budget import infer_pair

A = [0, 0, 10, 10]
B = [10, 0, 20, 10]
C = [20, 0, 30, 10]
ITEMS = [(0.8, A), (0.7, B), (0.65, C)]


def unexpected(*args):
    pytest.fail("unexpected callback")


@pytest.mark.parametrize("limit", ["base", 2, None])
@pytest.mark.parametrize("items", [[], ITEMS[:1]])
def test_no_pair_no_work(items, limit):
    assert infer_pair(
        items,
        None,
        limit=limit,
        embed=unexpected,
        rerank=unexpected,
        identify=unexpected,
    ) == (None, None, 0)


@pytest.mark.parametrize("limit", [0, 1, True, 2.0, "all"])
def test_invalid_limit(limit):
    with pytest.raises(ValueError, match="invalid_proposal_limit"):
        infer_pair(
            ITEMS,
            None,
            limit=limit,
            embed=unexpected,
            rerank=unexpected,
            identify=unexpected,
        )


def test_base_ranks_before_embedding():
    calls = []

    def embed(box):
        calls.append(box)
        return box[0]

    output = infer_pair(
        ITEMS,
        (A, C),
        limit="base",
        embed=embed,
        rerank=unexpected,
        identify=lambda pair, vectors: vectors,
    )
    assert output == ((A, C), [0, 20], 2)
    assert calls == [A, C]


@pytest.mark.parametrize("limit,size", [(2, 2), (3, 3), (6, 3), (None, 3)])
def test_rerank_preserves_tie_order_and_reuses_vectors(limit, size):
    items = [(0.8, A), (0.7, B), (0.7, list(A))]
    calls = []

    def embed(box):
        calls.append(box)
        return len(calls)

    def rerank(rows, prior, vectors):
        assert rows == items[:size] and prior == (B, A)
        assert vectors == list(range(1, size + 1))
        return rows[-1][1], rows[0][1]

    def identify(pair, vectors):
        assert pair[0] is items[size - 1][1] and pair[1] is A
        assert vectors == [size, 1]
        return None

    pair, decision, count = infer_pair(
        items, (B, A), limit=limit, embed=embed, rerank=rerank, identify=identify
    )
    assert pair and decision is None and count == len(calls) == size


def test_missing_result_preserves_embedding_count():
    assert infer_pair(
        ITEMS,
        None,
        limit=2,
        embed=tuple,
        rerank=lambda *args: None,
        identify=unexpected,
    ) == (None, None, 2)


@pytest.mark.parametrize("pair", [(A, C), (B, B)])
def test_pair_must_use_distinct_shortlisted_proposals(pair):
    with pytest.raises(ValueError, match="pair_outside_shortlist"):
        infer_pair(
            ITEMS,
            None,
            limit=2,
            embed=tuple,
            rerank=lambda *args: pair,
            identify=unexpected,
        )


@pytest.mark.parametrize(
    "encoders", [{}, {"embed": unexpected, "embed_batch": unexpected}]
)
def test_exactly_one_encoder_required(encoders):
    with pytest.raises(ValueError, match="expected_one_encoder"):
        infer_pair(
            ITEMS,
            None,
            limit=2,
            rerank=unexpected,
            identify=unexpected,
            **encoders,
        )


@pytest.mark.parametrize("limit", ["base", 2, None])
@pytest.mark.parametrize("delta", [-1, 1])
def test_batch_requires_one_vector_per_box(limit, delta):
    with pytest.raises(ValueError, match="invalid_batch_size"):
        infer_pair(
            ITEMS,
            None,
            limit=limit,
            embed_batch=lambda boxes: [0] * (len(boxes) + delta),
            rerank=unexpected,
            identify=unexpected,
        )


@pytest.mark.parametrize("limit", ["base", 2, None])
@pytest.mark.parametrize("items", [[], ITEMS[:1]])
def test_batch_skips_incomplete_pair(items, limit):
    assert infer_pair(
        items,
        None,
        limit=limit,
        embed_batch=unexpected,
        rerank=unexpected,
        identify=unexpected,
    ) == (None, None, 0)


@pytest.mark.parametrize(
    "limit,expected", [("base", [A, C]), (2, [A, B]), (6, [A, B, C]), (None, [A, B, C])]
)
def test_one_batch_matches_serial_decision_and_vector_count(limit, expected):
    calls = []

    def batch(boxes):
        calls.append(list(boxes))
        return tuple(box[0] for box in boxes)

    def evaluate(**encoder):
        return infer_pair(
            ITEMS,
            (A, C),
            limit=limit,
            rerank=unexpected if limit == "base" else lambda rows, *_: (rows[-1][1], A),
            identify=lambda pair, vectors: list(vectors),
            **encoder,
        )

    result = evaluate(embed_batch=batch)
    assert result == evaluate(embed=lambda box: box[0])
    assert result[2] == len(expected)
    assert calls == [expected]


def test_batch_preserves_duplicate_box_positions_and_refusal():
    duplicate = list(A)
    items = [(0.8, A), (0.7, B), (0.6, duplicate)]

    def rerank(rows, prior, vectors):
        assert vectors == [1, 2, 3]
        return duplicate, A

    def identify(pair, vectors):
        assert pair[0] is duplicate and pair[1] is A
        assert vectors == [3, 1]
        return None

    assert infer_pair(
        items,
        None,
        limit=None,
        embed_batch=lambda boxes: (1, 2, 3),
        rerank=rerank,
        identify=identify,
    ) == ((duplicate, A), None, 3)


def test_batch_counts_vectors_even_if_reranker_abstains():
    assert infer_pair(
        ITEMS,
        None,
        limit=None,
        embed_batch=lambda boxes: [1, 2, 3],
        rerank=lambda *args: None,
        identify=unexpected,
    ) == (None, None, 3)


def test_shared_box_reference_keeps_proposal_index():
    from venom_module_vision.instance_ranking import rank_pair

    def rerank(rows, prior, vectors):
        return rank_pair(
            rows, prior, appearance=[[-1, -1], [1, -1], [-1, 1]], weight=1
        )[0]

    pair, decision, count = infer_pair(
        [(0.9, A), (0.8, B), (0.7, A)],
        None,
        limit=None,
        embed_batch=lambda boxes: [1, 2, 3],
        rerank=rerank,
        identify=lambda pair, vectors: vectors,
    )
    assert pair is not None and pair[0] is B and pair[1] is A
    assert decision == [2, 3] and count == 3

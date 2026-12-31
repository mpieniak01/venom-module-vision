"""One-to-one offline pairing by receipt on one host clock, not exposure time."""

from itertools import pairwise


def _check_times(times: list[int]) -> None:
    if (
        type(times) is not list
        or len(times) > 300
        or any(type(t) is not int for t in times)
        or any(a >= b for a, b in pairwise(times))
    ):
        raise ValueError("invalid_receipt_times")


def pair_receipts(
    rider_ns: list[int], xiaomi_ns: list[int], max_gap_ms: int = 100
) -> list[tuple[int, int]]:
    """Return increasing zero-based (Rider, Xiaomi) indexes from one host.

    Maximize pair count, then minimize total absolute receipt gap. Exact ties
    prefer matching both current frames, then keeping the current Rider frame.
    No clock offset or exposure synchronization can be inferred from this.
    """
    _check_times(rider_ns)
    _check_times(xiaomi_ns)
    if type(max_gap_ms) is not int or not 0 <= max_gap_ms <= 250:
        raise ValueError("invalid_receipt_gap")
    limit = max_gap_ms * 1_000_000

    # Each suffix either pairs the two heads or skips one. Scores compare
    # lexicographically as (count, negative total gap in integer nanoseconds).
    n, m = len(rider_ns), len(xiaomi_ns)
    skip_rider, skip_xiaomi, match = range(3)
    steps = [bytearray(m) for _ in range(n)]
    below = [(0, 0)] * (m + 1)
    for i in reversed(range(n)):
        row = [(0, 0)] * (m + 1)
        for j in reversed(range(m)):
            if below[j] > row[j + 1]:
                row[j], steps[i][j] = below[j], skip_rider
            else:
                row[j], steps[i][j] = row[j + 1], skip_xiaomi
            gap = abs(rider_ns[i] - xiaomi_ns[j])
            if gap <= limit:
                count, score = below[j + 1]
                candidate = (count + 1, score - gap)
                if candidate >= row[j]:
                    row[j], steps[i][j] = candidate, match
        below = row

    pairs = []
    i = j = 0
    while i < n and j < m:
        step = steps[i][j]
        if step == match:
            pairs.append((i, j))
        if step != skip_xiaomi:
            i += 1
        if step != skip_rider:
            j += 1
    return pairs

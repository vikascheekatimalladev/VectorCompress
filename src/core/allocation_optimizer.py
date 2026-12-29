"""Prefix-constrained, deterministic allocation for independent channel blocks."""
from dataclasses import dataclass
import heapq
from typing import Sequence

import numpy as np

from .block_processor import Block
from .images import integer
from .svd_engine import dtype_of

MAX_BUDGET = 56 * 1024**2


def component_cost(block: Block, precision: str) -> int:
    """One U column, one singular value and one Vt row."""
    return (block.height + block.width + 1) * dtype_of(precision).itemsize


def priority(sigma: float, cost: int) -> float:
    """Marginal ideal squared-error reduction per additional factor byte."""
    if not np.isfinite(sigma) or sigma < 0 or cost <= 0:
        raise ValueError("Expected a nonnegative singular value and positive component cost.")
    return float(sigma)**2 / cost


@dataclass(frozen=True)
class Allocation:
    ranks: np.ndarray
    used: int
    common_rank: int | None
    next_cost: int | None


def allocate_components(blocks: Sequence[Block], spectra: Sequence[np.ndarray],
                        available: np.ndarray, budget: int, precision: str,
                        minimum: int, maximum: int, *, uniform: bool = False,
                        skip_unaffordable: bool = False) -> Allocation:
    """Allocate from sorted block spectra. Ties follow channel and spatial index.

    The studio stops at the first unaffordable winner, keeping the same prefix
    across budgets. The legacy API can skip expensive candidates as in v1.
    """
    limit = integer(budget, 0, MAX_BUDGET, "Factor budget in bytes")
    high = integer(maximum, 1, 128, "Maximum rank")
    low = integer(minimum, 0, high, "Minimum rank")
    if not blocks or len(blocks) != len(spectra) or len(blocks) != len(available):
        raise ValueError("Expected one spectrum and rank per channel block.")
    costs = np.array([component_cost(b, precision) for b in blocks], dtype=np.int64)
    caps = np.empty(len(blocks), dtype=np.int64)
    for i, (b, s, rank) in enumerate(zip(blocks, spectra, available)):
        s = np.asarray(s)
        if (s.ndim != 1 or s.dtype.kind not in "iuf" or not np.isfinite(s).all()
                or np.any(s < 0) or np.any(s[1:] > s[:-1])):
            raise ValueError("Expected a finite, nonnegative, descending block spectrum.")
        if len(s) != min(b.height, b.width):
            raise ValueError("Spectrum length does not match its block.")
        caps[i] = min(high, integer(rank, 0, len(s), "Available rank"))
    ranks = np.minimum(caps, low)
    used = int(costs @ ranks)
    if used > limit:
        raise ValueError(f"Minimum rank needs {used:,} factor bytes. Increase the budget or lower the minimum.")
    if uniform:
        # Adjacent common ranks have nondecreasing total cost, even at edges.
        left, right = 0, int(caps.max())
        while left < right:
            mid = (left + right + 1)//2
            if int(costs @ np.minimum(caps, mid)) <= limit:
                left = mid
            else:
                right = mid - 1
        ranks = np.minimum(caps, left)
        return Allocation(ranks, int(costs @ ranks), left, None)

    heap = []

    def offer(i: int) -> None:
        k = int(ranks[i])
        if k < caps[i]:
            gain = priority(spectra[i][k], int(costs[i]))
            if gain > 0:
                heapq.heappush(heap, (-gain, i))

    for i in range(len(ranks)):
        offer(i)
    while heap:
        _, i = heapq.heappop(heap)
        cost = int(costs[i])
        if used + cost > limit:
            if skip_unaffordable:
                continue
            return Allocation(ranks, used, None, cost)
        ranks[i] += 1
        used += cost
        offer(i)
    return Allocation(ranks, used, None, None)

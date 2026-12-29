"""Session-local previews and rank experiments. No UI or file-format dependencies."""
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from time import perf_counter

import numpy as np

from .images import Frame, Source, integer, pixels
from .quality_metrics import energy_breakdown, quality, theoretical_storage
from .reconstruction import reconstruct
from .svd_engine import Spectra, dtype_of, model_meta, truncate

MAX_TRIALS = 12
MAX_SCORES = 32


def rank_limits(frame: Frame) -> tuple[int, int]:
    """Return the geometric rank bound and the largest randomized prefix."""
    bound = min(frame.pixels.shape[:2])
    return bound, min(bound, 384)


def default_rank(limit: int) -> int:
    """Start around six percent of the available directions, capped at 32."""
    return max(1, min(32, round(limit * 0.06)))


def experiment_ranks(ranks: Iterable[int], limit: int) -> tuple[int, ...]:
    """Validate the entire selection before starting any reconstruction."""
    selected = sorted({integer(k, 1, limit, "Comparison rank") for k in ranks})
    if not 1 <= len(selected) <= MAX_TRIALS:
        raise ValueError(f"Choose 1 to {MAX_TRIALS} distinct ranks.")
    return tuple(selected)


@dataclass
class Preview:
    """A single rendered rank, independent of archive generation."""
    frame: Frame
    stats: dict
    details: dict
    meta: dict

    @cached_property
    def png(self) -> bytes:
        return self.frame.png()


class RankStudy:
    """Reuse a Phase 2 decomposition and keep only one preview plus small metric rows."""

    def __init__(self, source: Source, spec: Spectra):
        if spec.frame is not source.frame:
            raise ValueError("The spectrum and image must belong to the same working copy.")
        self.source = source
        self.spec = spec
        self.limit = spec.limit
        self.summary = spec.summary()
        self.names = ("Gray",) if len(spec.triples) == 1 else ("Red", "Green", "Blue")
        self.values = np.stack([s for _, s, _ in spec.triples])
        self.prefix = np.cumsum(self.values ** 2, axis=1)
        # For partial SVD the missing tail is absent from the returned spectrum.
        # ||A||_F^2 includes that tail and needs no second decomposition.
        if self.summary["partial"]:
            self.total = np.array([np.einsum("ij,ij->", plane, plane, dtype=np.float64)
                                   for plane in source.frame.channels])
        else:
            self.total = self.prefix[:, -1].copy()
        self._scores: OrderedDict[tuple[int, str], dict] = OrderedDict()
        self._current: Preview | None = None

    def channel_details(self, k: int) -> list[dict]:
        """Return rank, tolerance, and energy per channel for the mathematics table."""
        k = integer(k, 1, self.limit, "Retained rank")
        rows = []
        for i, name in enumerate(self.names):
            total = float(self.total[i])
            retained = min(total, float(self.prefix[i, k - 1]))
            rows.append(dict(channel=name, rank=self.summary["rank"][i],
                             tolerance=self.summary["tolerance"][i], total=total,
                             retained=retained, discarded=total-retained))
        return rows

    def _frame(self, k: int, precision: str) -> Frame:
        # Allocate one output and operate one channel at a time. Float64 can
        # use prefix views directly. Float32 only copies the factors it uses.
        source = self.source.frame
        output = np.empty(source.channels.shape, dtype=dtype_of(precision))
        for i, factors in enumerate(self.spec.triples):
            if precision == "float64":
                output[i] = reconstruct(factors, k)
            else:
                output[i] = reconstruct(truncate(factors, k, precision))
        return pixels(output, source.alpha)

    def _evaluate(self, k: int, precision: str, render: bool) -> tuple[Frame | None, dict]:
        key = (k, precision)
        stats = self._scores.get(key)
        frame = None
        if render or stats is None:
            start = perf_counter()
            frame = self._frame(k, precision)
            ms = (perf_counter() - start) * 1000
        if stats is None:
            stats = dict(algorithm="svd", rank=k, precision=precision,
                         components=k * len(self.names), reconstruction_ms=ms,
                         decomposition_ms=self.spec.seconds * 1000,
                         source_bytes=self.source.meta["file_bytes"],
                         partial_spectrum=self.summary["partial"],
                         vcomp_bytes=None, ratio=None, saved_pct=None,
                         **quality(self.source.frame, frame),
                         **energy_breakdown(self.prefix, self.total, k),
                         **theoretical_storage(self.source.frame, k, precision))
            self._scores[key] = stats
            if len(self._scores) > MAX_SCORES:
                self._scores.popitem(last=False)
        self._scores.move_to_end(key)
        row = stats.copy()
        if render:
            row["reconstruction_ms"] = ms
        return frame, row

    def preview(self, k: int, precision: str = "float32") -> Preview:
        """Produce a rounded and clipped image without changing the input."""
        k = integer(k, 1, self.limit, "Retained rank")
        dtype_of(precision)
        current = self._current
        if current and current.stats["rank"] == k and current.stats["precision"] == precision:
            return current
        frame, stats = self._evaluate(k, precision, True)
        meta = model_meta(self.source.frame, "svd", precision, rank=k,
                          solver=self.spec.method, cap=self.limit)
        self._current = Preview(frame, stats, self.summary, meta)
        return self._current

    def compare(self, ranks: Iterable[int], precision: str = "float32") -> list[dict]:
        """Measure each requested rank, leaving the selected preview unchanged."""
        ranks = experiment_ranks(ranks, self.limit)
        dtype_of(precision)
        return [self._evaluate(k, precision, False)[1] for k in ranks]

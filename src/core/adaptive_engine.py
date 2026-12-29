"""Session-independent block experiments with a shared, immutable SVD fit."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .adaptive import fit_tiles
from .adaptive_reconstruction import reconstruct_blocks
from .allocation_optimizer import component_cost, priority
from .images import Frame, Source, integer, pixels
from .quality_metrics import quality
from .storage_metrics import block_budget, block_storage
from .svd_engine import Model, dtype_of


@dataclass
class BlockResult:
    model: Model
    frame: Frame
    stats: dict
    details: dict
    archive: bytes | None = None

    @property
    def meta(self) -> dict:
        return self.model.meta


class BlockStudy:
    """Change budgets, bounds and the selected block without refitting the image."""

    def __init__(self, source: Source, height: int = 32, width: int = 32,
                 precision: str = "float32", *, rtol: float | None = None):
        dtype_of(precision)
        self.source = source
        self.precision = precision
        self.tiles = fit_tiles(source.frame, height, width, rtol=rtol)
        self.costs = np.array([component_cost(b, precision) for b in self.tiles.blocks])
        self.energy = np.array([s@s for _,s,_ in self.tiles.triples])
        self._key = None
        self._pair = None
        self._sweep = None

    def _evaluate(self, target: int, minimum: int, maximum: int, uniform: bool) -> BlockResult:
        t = self.tiles
        budget, alpha = block_budget(t.frame, total_bytes=target)
        start = perf_counter()
        model = t.allocate(budget, self.precision, minimum, maximum, uniform, legacy=False)
        elapsed = (perf_counter()-start)*1000
        p = model.meta["params"]
        p["target_bytes"] = target
        ranks = model.arrays["ranks"]
        start = perf_counter()
        values, errors = reconstruct_blocks(t.frame.channels.shape, t.height, t.width,
                                            ranks, model.arrays["packed"], measure=t.frame.channels)
        frame = pixels(values, t.frame.alpha)
        ms = (perf_counter()-start)*1000
        scores = quality(t.frame, frame)
        tail = np.array([s[int(k):] @ s[int(k):] for (_,s,_), k in zip(t.triples, ranks.flat)])
        sizes = block_storage(t.frame, target, model.factor_bytes)
        stats = dict(algorithm=model.meta["algorithm"], rank=float(ranks.mean()),
                     common_rank=p["common_rank"], precision=self.precision,
                     factor_values=p["values"], source_bytes=self.source.meta["file_bytes"],
                     vcomp_bytes=None, saved_pct=None, ratio=None, next_cost=p["next_cost"],
                     allocation_ms=elapsed, decomposition_ms=t.seconds*1000, reconstruction_ms=ms,
                     sse=float(errors.sum()), discarded_energy=float(tail.sum()),
                     pixel_sse=scores["mse"]*t.frame.pixels.size, **sizes, **scores)
        source, decoded = t.frame.channels, frame.channels
        mse = np.empty(len(t.blocks))
        for i,b in enumerate(t.blocks):
            diff = source[b.region].astype(np.float64) - decoded[b.region]
            mse[i] = np.einsum("ij,ij->", diff, diff) / diff.size
        details = dict(ranks=ranks.tolist(), block_sse=errors.reshape(t.shape).tolist(),
                       block_mse=mse.reshape(t.shape).tolist(),
                       discarded=tail.reshape(t.shape).tolist(),
                       energy=self.energy.reshape(t.shape).tolist())
        return BlockResult(model, frame, stats, details)

    def compare(self, *, total_bytes: int | None = None, percent: float | None = None,
                minimum: int = 0, maximum: int | None = None) -> tuple[BlockResult, BlockResult]:
        """Return uniform and greedy results at one alpha-inclusive ceiling."""
        limit, alpha = block_budget(self.source.frame, total_bytes=total_bytes, percent=percent)
        bound = min(self.tiles.height, self.tiles.width)
        high = bound if maximum is None else integer(maximum, 1, bound, "Maximum rank")
        low = integer(minimum, 0, high, "Minimum rank")
        key = (limit+alpha, low, high)
        if self._key != key:
            self._pair = None
            self._key = None
            self._sweep = None
            self._pair = (self._evaluate(*key, True), self._evaluate(*key, False))
            self._key = key
        return self._pair

    def contains(self, result: BlockResult) -> bool:
        return self._pair is not None and any(r is result for r in self._pair)

    @property
    def sweep_rows(self) -> list[dict]:
        return self._sweep[1] if self._sweep else []

    def inspect(self, channel: int, index: int) -> dict:
        """Return one actual spectrum and the next greedy choice at the selected budget."""
        if self._pair is None:
            raise ValueError("Compare a budget before inspecting a block.")
        c, ny, nx = self.tiles.shape
        i = integer(channel, 0, c-1, "Channel")*ny*nx + integer(index, 0, ny*nx-1, "Block")
        block = self.tiles.blocks[i]
        s = self.tiles.triples[i][1]
        u, a = self._pair
        k = int(a.model.arrays["ranks"].flat[i])
        cost = int(self.costs[i])
        cap = min(self.tiles.available[i], a.meta["params"]["maximum"])
        return dict(index=index, channel=channel, row=block.row, col=block.col, height=block.height,
                    width=block.width, singular_values=s.tolist(), energy=float(self.energy[i]),
                    available=int(self.tiles.available[i]), uniform=int(u.model.arrays["ranks"].flat[i]),
                    adaptive=k, cost=cost, discarded=float(s[k:]@s[k:]),
                    priority=priority(s[k],cost) if k<cap else None,
                    sse=a.details["block_sse"][channel][index//nx][index%nx])

    def sweep(self, points: int = 5) -> list[dict]:
        """Measure both methods at feasible byte targets, without replacing the preview."""
        if self._pair is None:
            raise ValueError("Select a budget before starting a comparison.")
        points = integer(points, 2, 9, "Sweep points")
        if self._sweep and self._sweep[0] == points:
            return self._sweep[1]
        target, low, high = self._key
        alpha = self._pair[0].stats["alpha_bytes"]
        floor = int(self.costs @ np.minimum(self.tiles.available, low)) + alpha
        targets = sorted(set(np.linspace(floor, target, points, dtype=np.int64).tolist()))
        rows = []
        for total in targets:
            for i, uniform in enumerate((True, False)):
                result = self._pair[i] if total == target else self._evaluate(total,low,high,uniform)
                rows.append({key: result.stats[key] for key in
                    ("algorithm","target_bytes","factor_bytes","sse","mse","psnr","ssim")})
        self._sweep = (points, rows)
        return rows

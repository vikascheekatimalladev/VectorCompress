"""Greedy marginal allocation and a uniform-rank reference at the same factor budget."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .images import Frame,integer
from .svd_engine import Model,dtype_of,model_meta

from .allocation_optimizer import allocate_components
from .adaptive_reconstruction import reconstruct_blocks, validate_stream
from .block_processor import Block, block_view, partition
from .matrix_analysis import analyze_spectrum
from .svd_engine import exact_svd


def geometry(c,h,w,th,tw):
    integer(th,4,128,"Tile height")
    integer(tw,4,128,"Tile width")
    ny, nx, blocks = partition(c, h, w, th, tw)
    return ny, nx, [b.location for b in blocks]


@dataclass
class Tiles:
    frame: Frame
    height: int
    width: int
    shape: tuple
    blocks: list[Block]
    available: np.ndarray
    triples: list
    seconds: float

    @property
    def locations(self):
        """Compatibility view for legacy models and reports."""
        return [b.location for b in self.blocks]

    def allocate(self, budget: int, precision="float32", minimum=0, maximum=None,
                 uniform=False, *, legacy=True) -> Model:
        """Select and pack prefixes. Existing v1 callers retain their allocation rules."""
        dt = dtype_of(precision)
        bound = min(self.width, self.height)
        maximum = bound if maximum is None else integer(maximum, 1, bound, "Maximum rank")
        spectra = [t[1] for t in self.triples]
        caps = np.array([len(s) for s in spectra]) if legacy else self.available
        plan = allocate_components(self.blocks, spectra, caps, budget, precision, minimum,
                                   maximum, uniform=uniform, skip_unaffordable=legacy)
        ranks, used = plan.ranks, plan.used
        packed=np.empty(used//dt.itemsize,dtype=dt)
        pos=0
        for k,(u,s,v) in zip(ranks,self.triples):
            if not k:
                continue
            for part in (u[:,:k],s[:k],v[:k]):
                packed[pos:pos+part.size]=part.ravel()
                pos+=part.size
        a={"ranks":ranks.astype("uint16").reshape(self.shape),"packed":packed}
        if self.frame.alpha is not None:
            a["alpha"]=self.frame.alpha
        meta=model_meta(self.frame,"uniform" if uniform else "adaptive",precision,
                        tile_h=self.height,tile_w=self.width,minimum=minimum,maximum=maximum,
                        budget_bytes=budget,values=len(packed),order="channel,row,column")
        if not legacy:
            meta["version"] = 3
            meta["params"].update(common_rank=plan.common_rank, next_cost=plan.next_cost)
        return Model(meta,a)

    def maps(self,model,decoded):
        texture=[]
        errors=[]
        for ch,y,x,h,w in self.locations:
            sl=np.s_[ch,y:y+h,x:x+w]
            src=self.frame.channels[sl].astype(float)
            texture.append(float(src.std()))
            errors.append(float(np.mean((src-decoded.channels[sl])**2)))
        return dict(complexity=np.array(texture).reshape(self.shape).mean(axis=0).tolist(),
                    rank_map=model.arrays["ranks"].mean(axis=0).tolist(),
                    block_mse=np.array(errors).reshape(self.shape).mean(axis=0).tolist())


def fit_tiles(frame: Frame, tile_h: int = 32, tile_w: int = 32, *,
              rtol: float | None = None, atol: float = 0.0) -> Tiles:
    """Fit reduced float64 SVD once. Rank is measured before storage rounding."""
    start = perf_counter()
    c, h, w = frame.channels.shape
    ny, nx, blocks = partition(c, h, w, tile_h, tile_w)
    triples = []
    available = np.empty(len(blocks), dtype=np.int64)
    for i, block in enumerate(blocks):
        matrix = block_view(frame, block)
        factors = exact_svd(matrix)
        available[i] = analyze_spectrum(factors[1], matrix.shape, rtol=rtol, atol=atol).rank
        triples.append(factors)
    return Tiles(frame, tile_h, tile_w, (c, ny, nx), blocks, available,
                 triples, perf_counter()-start)


def validate_tiles(model: Model) -> list:
    """Keep the original archive checks for version 1 files."""
    m = model.meta
    p = m["params"]
    ny, nx, blocks = partition(m["channels"], m["height"], m["width"], p["tile_h"], p["tile_w"])
    high = integer(p["maximum"], 1, min(p["tile_h"], p["tile_w"]), "Maximum rank")
    low = integer(p["minimum"], 0, high, "Minimum rank")
    budget = integer(p["budget_bytes"], 0, 56*1024**2, "Factor budget")
    ranks = model.arrays["ranks"]
    if (ranks.shape != (m["channels"],ny,nx) or p["order"] != "channel,row,column"
            or model.factor_bytes > budget):
        raise ValueError("Incorrect layout or factor budget.")
    validate_stream(blocks, ranks, model.arrays["packed"], minimum=low, maximum=high)
    return [b.location for b in blocks]


def decode_tiles(model: Model) -> np.ndarray:
    """Reconstruct the existing packed Model API with the common block decoder."""
    m = model.meta
    p = m["params"]
    if m["version"] == 1:
        validate_tiles(model)
    shape = (m["channels"],m["height"],m["width"])
    return reconstruct_blocks(shape, p["tile_h"], p["tile_w"],
                              model.arrays["ranks"], model.arrays["packed"])[0]

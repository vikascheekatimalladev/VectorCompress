"""PCA previews, numerical summaries and visualisation data independent of Streamlit."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .compression_studio import Preview
from .images import Source, integer
from .pca_engine import Patches
from .quality_metrics import quality
from .svd_engine import dtype_of, model_meta


@dataclass
class PatchPreview(Preview):
    exportable: bool = False
    archive: bytes | None = None


def patch_preview(source: Source, study: Patches, k: int, precision: str) -> PatchPreview:
    """Score the cropped and rounded reconstruction separately from the padded dataset."""
    if study.frame is not source.frame:
        raise ValueError("The fit belongs to a different working image.")
    fit, grid = study.fit, study.data.grid
    k = integer(k,0,fit.rank,"Retained components")
    dtype = dtype_of(precision)
    old = study.preview
    if old is not None and (old.stats["rank"],old.stats["precision"]) == (k,precision):
        return old
    start = perf_counter()
    frame = study.reconstruct(k,precision)
    elapsed = (perf_counter()-start)*1000
    retained = float(fit.cumulative[k-1]) if k else 0.0
    count = grid.features + k*(grid.features+grid.count)
    size = count*dtype.itemsize
    estimate = size + (0 if frame.alpha is None else frame.alpha.nbytes)
    details = dict(patches=grid.count,features=grid.features,patch_rows=grid.rows,
                   patch_columns=grid.columns,bound=fit.bound,numerical_rank=fit.rank,
                   tolerance=fit.tolerance,variance=fit.explained_variance.tolist(),
                   explained_variance=fit.ratios.tolist(),cumulative=fit.cumulative.tolist(),
                   feature_mse=fit.error_curve.tolist(),retained_variance=retained)
    stats = dict(algorithm="pca", rank=k, precision=precision, components=k,
                 retained_variance=retained, decomposition_ms=study.seconds*1000,
                 reconstruction_ms=elapsed, source_bytes=source.meta["file_bytes"],
                 pixel_bytes=source.frame.nbytes, factor_values=count, factor_bytes=size,
                 estimated_bytes=estimate,estimated_savings=100*(1-estimate/frame.nbytes),
                 vcomp_bytes=None,ratio=None,saved_pct=None,**quality(source.frame,frame))
    meta = model_meta(source.frame,"pca",precision,side=study.side,components=k,
                      padding=study.data.padding,solver=fit.solver)
    study.preview = PatchPreview(frame,stats,details,meta,2<=study.side<=16 and 1<=k<=128)
    return study.preview


def score_sample(study: Patches, limit: int = 3000) -> tuple[np.ndarray,np.ndarray]:
    """Sample deterministically while retaining true observation IDs for hover labels."""
    n = study.data.grid.count
    step = (n+integer(limit,1,65536,"Plot sample count")-1)//limit
    ids = np.arange(0,n,step)
    return ids, study.scores[ids,:min(3,study.fit.rank)]

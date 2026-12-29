"""Legacy byte measurements. Keep the original quality import path available."""
import numpy as np

from .quality_metrics import quality


def byte_metrics(source,model,actual):
    raw=source.frame.nbytes
    alpha=source.frame.alpha
    estimate=model.factor_bytes+(0 if alpha is None else alpha.nbytes)
    upload=source.meta["file_bytes"]
    return dict(source_bytes=upload,pixel_bytes=raw,factor_bytes=model.factor_bytes,
                factor_values=model.factor_bytes//np.dtype(model.meta["precision"]).itemsize,
                estimated_bytes=estimate,estimated_savings=100*(1-estimate/raw),
                vcomp_bytes=actual,ratio=upload/actual if actual else None,
                saved_pct=100*(1-actual/upload) if actual else None)

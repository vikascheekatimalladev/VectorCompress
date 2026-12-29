"""Measurements for a finalized, locally generated SVD export."""
from io import BytesIO
from zipfile import ZipFile

from decimal import Decimal
from numbers import Real
import math
from .allocation_optimizer import MAX_BUDGET
from .images import Frame, Source, integer
from .quality_metrics import theoretical_storage


def storage_metrics(source: Source, rank: int, precision: str, archive: bytes) -> dict:
    """Compare the finalized download with upload, working pixels and raw model.

    The framing cost counts the ZIP structures and compressed manifest. The
    signed net difference also includes NPY headers and the effect of DEFLATE.
    """
    sizes = theoretical_storage(source.frame, rank, precision)
    return dict(**sizes, precision=precision, **archive_metrics(source, sizes["estimated_bytes"], archive))


def archive_metrics(source: Source, estimated: int, archive: bytes) -> dict:
    """Measure finalized files separately from raw storage, for either SVD layout."""
    actual = len(archive)
    if not actual:
        raise ValueError("Generate a .vcomp file before measuring it.")
    upload = source.meta["file_bytes"]
    working = source.frame.nbytes
    original = source.meta["decoded_bytes"]
    with ZipFile(BytesIO(archive)) as z:
        compressed_arrays = sum(i.compress_size for i in z.infolist() if i.filename.startswith("arrays/"))
        index_bytes = z.getinfo("arrays/blocks.npy").compress_size if "arrays/blocks.npy" in z.namelist() else 0
    return dict(index_compressed_bytes=index_bytes, source_bytes=upload, original_pixel_bytes=original,
                vcomp_bytes=actual, saved_pct=100*(upload-actual)/upload, ratio=upload/actual,
                pixel_saved_pct=100*(working-actual)/working,
                original_pixel_saved_pct=100*(original-actual)/original,
                serialization_overhead_bytes=actual-compressed_arrays,
                net_serialization_bytes=actual-estimated)

def block_budget(frame: Frame, *, total_bytes: int | None = None,
                 percent: float | None = None) -> tuple[int, int]:
    """Resolve a total pixel-relative target to (factor bytes, mandatory alpha bytes)."""
    if (total_bytes is None) == (percent is None):
        raise ValueError("Choose exactly one byte or percentage target.")
    if percent is not None:
        if (not isinstance(percent, Real) or isinstance(percent, bool)
                or not math.isfinite(percent) or not 0 <= percent <= 100):
            raise ValueError("Pixel budget percentage must be between 0 and 100.")
        total_bytes = int(Decimal(str(percent)) * frame.nbytes / 100)
    target = integer(total_bytes, 0, MAX_BUDGET, "Total numerical budget")
    alpha = 0 if frame.alpha is None else frame.alpha.nbytes
    if target < alpha:
        raise ValueError(f"Alpha alone needs {alpha:,} bytes. Increase the total budget.")
    return target-alpha, alpha


def block_storage(frame: Frame, target: int, used: int) -> dict:
    """The numerical ceiling includes alpha. Index and ZIP bytes are reported separately."""
    limit, alpha = block_budget(frame, total_bytes=target)
    used = integer(used, 0, limit, "Allocated factor bytes")
    return dict(target_bytes=target, budget_bytes=limit, factor_bytes=used, alpha_bytes=alpha,
                unused_bytes=limit-used, utilization_pct=100*(used+alpha)/target if target else 0.0,
                factor_utilization_pct=100*used/limit if limit else 0.0, pixel_bytes=frame.nbytes,
                estimated_bytes=used+alpha, estimated_savings=100*(1-(used+alpha)/frame.nbytes))

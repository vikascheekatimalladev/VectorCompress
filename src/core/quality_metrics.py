"""Comparisons for uint8 arrays. Alpha is stored separately and never scored."""
import math
import numpy as np
from .images import Frame, integer
from .svd_engine import dtype_of


def _ssim_plane(a,b,k):
    # Uniform valid windows and sample covariances, matching the cropped
    # interior of skimage's default SSIM when scikit-image is unavailable.
    def mean(z):
        t=np.pad(z,((1,0),(1,0))).cumsum(0).cumsum(1)
        return (t[k:,k:]-t[k:,:-k]-t[:-k,k:]+t[:-k,:-k])/(k*k)
    a,b=a.astype(float),b.astype(float)
    x,y=mean(a),mean(b)
    adj=k*k/(k*k-1)
    vx=(mean(a*a)-x*x)*adj
    vy=(mean(b*b)-y*y)*adj
    cov=(mean(a*b)-x*y)*adj
    c1,c2=(.01*255)**2,(.03*255)**2
    return float((((2*x*y+c1)*(2*cov+c2))/((x*x+y*y+c1)*(vx+vy+c2))).mean())


def quality(original: Frame | np.ndarray, result: Frame | np.ndarray) -> dict:
    """Evaluate uint8 grayscale or RGB samples. Alpha is excluded from scoring."""
    original = original if isinstance(original, Frame) else Frame(np.asarray(original))
    result = result if isinstance(result, Frame) else Frame(np.asarray(result))
    a, b = original.pixels, result.pixels
    if a.shape!=b.shape:
        raise ValueError("Compare images of the same shape and colour model.")
    diff=a.astype(np.float32)-b
    mse=float(np.mean(diff*diff,dtype=np.float64))
    psnr=math.inf if mse==0 else 10*math.log10(255**2/mse)
    win=min(7,min(a.shape[:2]))
    if win%2==0:
        win-=1
    ssim=None
    if win>=3:
        try:
            from skimage.metrics import structural_similarity
            ssim=float(structural_similarity(a,b,data_range=255,win_size=win,
                                              channel_axis=-1 if a.ndim==3 else None))
        except ImportError:
            ssim=float(np.mean([_ssim_plane(x,y,win) for x,y in zip(original.channels,result.channels)]))
    return dict(mse=mse,psnr=psnr,ssim=ssim)



def energy_breakdown(squared_prefix: np.ndarray, total: np.ndarray, k: int) -> dict:
    """Sum squared singular values across channels, weighted by source energy.

    The input contains cumulative squared singular values by channel. The
    denominator always covers the full image, even for randomized prefixes.
    An all-zero signal loses no energy and is assigned a fraction of one.
    """
    k = integer(k, 1, squared_prefix.shape[1], "Retained rank")
    retained = np.minimum(squared_prefix[:, k - 1], total)
    original = float(total.sum())
    kept = float(retained.sum())
    lost = max(0.0, original - kept)
    return dict(total_energy=original, retained_energy=kept, discarded_energy=lost,
                energy_fraction=kept / original if original else 1.0)


def theoretical_storage(frame: Frame, k: int, precision: str = "float32") -> dict:
    """Distinguish scalar counts from bytes in factors and raw 8-bit samples."""
    c, m, n = frame.channels.shape
    k = integer(k, 1, min(m, n), "Retained rank")
    original = c * m * n
    factors = c * k * (m + n + 1)
    factor_bytes = factors * dtype_of(precision).itemsize
    alpha = 0 if frame.alpha is None else frame.alpha.nbytes
    return dict(original_values=original, factor_values=factors,
                theoretical_savings=100 * (1 - factors / original),
                theoretical_ratio=original / factors,
                factor_bytes=factor_bytes, alpha_bytes=alpha, pixel_bytes=frame.nbytes,
                estimated_bytes=factor_bytes + alpha,
                estimated_savings=100 * (1 - (factor_bytes + alpha) / frame.nbytes))

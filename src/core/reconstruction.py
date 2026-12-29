"""SVD synthesis in floating point, with explicit conversion at the image boundary."""
from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .images import integer, pixels

Factors: TypeAlias = tuple[NDArray, NDArray, NDArray]
Ranks: TypeAlias = int | Sequence[int] | None


def checked_factors(factors: Factors) -> Factors:
    """Validate compact, truncated or full real factors, including a rank-zero prefix."""
    if not isinstance(factors, (tuple, list)) or len(factors) != 3:
        raise ValueError("Expected (U, singular values, Vt).")
    u, s, vt = (np.asarray(x) for x in factors)
    if u.ndim != 2 or s.ndim != 1 or vt.ndim != 2:
        raise ValueError("Expected two matrices and a one-dimensional singular spectrum.")
    m, n, r = u.shape[0], vt.shape[1], s.size
    compact = u.shape[1] == vt.shape[0] == r
    full = r == min(m, n) and u.shape[1] == m and vt.shape[0] == n
    if not m or not n or r > min(m, n) or not (compact or full):
        raise ValueError("Incompatible SVD factor shapes.")
    if any(x.dtype.kind not in "iuf" or not np.isfinite(x).all() for x in (u, s, vt)):
        raise ValueError("Factors must contain finite real values.")
    if np.any(s < 0):
        raise ValueError("Singular values cannot be negative.")
    dtype = np.result_type(u, s, vt, np.float32)
    return u.astype(dtype, copy=False), s.astype(dtype, copy=False), vt.astype(dtype, copy=False)


def reconstruct(factors: Factors, k: int | None = None) -> NDArray:
    """Return U[:, :k] diag(s[:k]) Vt[:k] without forming a diagonal array.

    None uses all supplied directions. No clipping or rounding is applied.
    """
    u, s, vt = checked_factors(factors)
    rank = s.size if k is None else integer(k, 0, s.size, "Retained rank")
    return (u[:, :rank] * s[:rank]) @ vt[:rank]


def reconstruct_channels(channels: Sequence[Factors], k: Ranks = None) -> NDArray:
    """Rebuild one or three equally sized channels as a floating (C, H, W) array."""
    if len(channels) not in (1, 3):
        raise ValueError("Expected one grayscale channel or three RGB channels.")
    if k is None or isinstance(k, (int, np.integer)):
        ranks = [k] * len(channels)
    elif isinstance(k, (tuple, list, np.ndarray)) and np.ndim(k) == 1 and len(k) == len(channels):
        ranks = [integer(v, 0, np.iinfo(np.int64).max, "Channel rank") for v in k]
    else:
        raise ValueError("Choose one rank or one integer rank per channel.")
    return np.stack([reconstruct(t, rank) for t, rank in zip(channels, ranks)])


def reconstruct_image(channels: Sequence[Factors], k: Ranks = None) -> NDArray[np.uint8]:
    """Round and clip independent channels to uint8 grayscale or channel-last RGB."""
    return pixels(reconstruct_channels(channels, k)).pixels

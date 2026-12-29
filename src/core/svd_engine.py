"""Exact and randomized SVD for individual matrices and Phase 1 image channels."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .images import Frame, integer, pixels
from .matrix_analysis import analyze_spectrum, as_matrix, numerical_rank, singular_values
from .reconstruction import Factors, checked_factors, reconstruct, reconstruct_channels

PRECISIONS = ("float32", "float64")
__all__ = [
    "exact_svd", "decompose", "truncate", "truncated_svd", "low_rank_approximation",
    "singular_values", "numerical_rank", "compare_svd", "decompose_image", "rebuild",
    "fit_svd", "Spectra", "Model", "dtype_of", "model_meta",
]


def dtype_of(precision: str) -> np.dtype:
    """Select the precision used to store model factors."""
    if precision not in PRECISIONS:
        raise ValueError("Select float32 or float64.")
    return np.dtype(precision)


def exact_svd(matrix: ArrayLike, *, full_matrices: bool = False) -> Factors:
    """Return (U, s, Vt) in float64, using an economy decomposition by default."""
    if not isinstance(full_matrices, bool):
        raise ValueError("full_matrices must be a boolean.")
    return tuple(np.linalg.svd(as_matrix(matrix), full_matrices=full_matrices))


def _randomized(a: NDArray, k: int, seed: int) -> Factors:
    """Use scikit-learn when installed, or an orthogonalized NumPy range finder."""
    try:
        from sklearn.utils.extmath import randomized_svd
    except ImportError:
        # Work with the tall orientation to reduce the cost of the final SVD.
        x = a.T if a.shape[1] > a.shape[0] else a
        omega = np.random.default_rng(seed).standard_normal((x.shape[1], min(x.shape[1], k + 10)))
        q = np.linalg.qr(x @ omega, mode="reduced")[0]
        for _ in range(4):
            z = np.linalg.qr(x.T @ q, mode="reduced")[0]
            q = np.linalg.qr(x @ z, mode="reduced")[0]
        u, s, vt = np.linalg.svd(q.T @ x, full_matrices=False)
        left = q @ u[:, :k]
        if a.shape[1] > a.shape[0]:
            return vt[:k].T, s[:k], left.T
        return left, s[:k], vt[:k]
    return randomized_svd(a, n_components=k, n_iter=4, random_state=seed)


def decompose(a: ArrayLike, method: str = "Exact", cap: int | None = None, *,
              seed: int = 23) -> Factors:
    """Compute reduced SVD or a seeded approximation with at most cap components."""
    if method == "Exact":
        return exact_svd(a)
    if method != "Randomized":
        raise ValueError("Choose Exact or Randomized.")
    x = as_matrix(a)
    n = min(x.shape)
    k = min(n, 64) if cap is None else integer(cap, 1, n, "Randomized rank cap")
    seed = integer(seed, 0, 2**32 - 1, "Seed")
    if k == n:
        return exact_svd(x)
    return _randomized(x, k, seed)


def truncate(triple: Factors, k: int, precision: str = "float64") -> Factors:
    """Make compact copies of the leading k components of an existing SVD."""
    u, s, vt = checked_factors(triple)
    k = integer(k, 0, len(s), "Rank")
    dtype = dtype_of(precision)
    return tuple(np.array(a, dtype=dtype, order="C", copy=True)
                 for a in (u[:, :k], s[:k], vt[:k]))


def truncated_svd(matrix: ArrayLike, k: int, method: str = "Exact", *,
                  seed: int = 23) -> Factors:
    """Return compact factors of shapes (m, k), (k,) and (k, n)."""
    x = as_matrix(matrix)
    k = integer(k, 0, min(x.shape), "Rank")
    if method not in ("Exact", "Randomized"):
        raise ValueError("Choose Exact or Randomized.")
    if k == 0:
        return np.empty((x.shape[0], 0)), np.empty(0), np.empty((0, x.shape[1]))
    return truncate(decompose(x, method, cap=k, seed=seed), k)


def low_rank_approximation(matrix: ArrayLike, k: int, method: str = "Exact", *,
                           seed: int = 23) -> NDArray:
    """Approximate a matrix with at most k directions, retaining real values."""
    return reconstruct(truncated_svd(matrix, k, method, seed=seed))


def compare_svd(matrix: ArrayLike, k: int, *, seed: int = 23) -> dict:
    """Compare like-sized prefixes using singular values and Frobenius errors."""
    x = as_matrix(matrix)
    # Scaled hypotenuse accumulation avoids squaring values near 1e+/-200.
    scale = float(np.hypot.reduce(x, axis=None))
    results = {}
    for method in ("Exact", "Randomized"):
        factors = truncated_svd(x, k, method, seed=seed)
        error = float(np.hypot.reduce(x - reconstruct(factors), axis=None))
        results[method] = dict(singular_values=factors[1], frobenius_error=error,
                               relative_error=error / scale if scale else 0.0)
    return results


def decompose_image(image: ArrayLike, method: str = "Exact", cap: int | None = None, *,
                    seed: int = 23) -> tuple[Factors, ...]:
    """Accept a grayscale (H, W) or an RGB (H, W, 3) array from Phase 1."""
    x = np.asarray(image)
    if x.ndim == 2:
        planes = (x,)
    elif x.ndim == 3 and x.shape[-1] == 3:
        planes = np.moveaxis(x, -1, 0)
    else:
        raise ValueError("Expected grayscale (H, W) or RGB (H, W, 3).")
    return tuple(decompose(plane, method, cap, seed=seed) for plane in planes)


# Backwards-compatible name used by the existing model and block modules.
rebuild = reconstruct


def model_meta(frame: Frame, method: str, precision: str, **params) -> dict:
    """Describe the working dimensions and parameters for the existing model format."""
    c, h, w = frame.channels.shape
    dtype_of(precision)
    return dict(version=1, algorithm=method, height=h, width=w, mode=frame.mode,
                channels=c, precision=precision, params=params)


@dataclass
class Model:
    """Stored numerical arrays and metadata for the existing image decoder."""
    meta: dict
    arrays: dict[str, np.ndarray]

    @property
    def factor_bytes(self) -> int:
        return sum(a.nbytes for k, a in self.arrays.items() if k not in ("alpha", "ranks"))

    def decode(self) -> Frame:
        """Decode from stored factors, keeping any original alpha plane."""
        method = self.meta["algorithm"]
        if method == "svd":
            triples = zip(self.arrays["u"], self.arrays["s"], self.arrays["vt"], strict=True)
            x = reconstruct_channels(tuple(triples))
        elif method == "pca":
            from .pca_engine import decode_patches
            x = decode_patches(self)
        elif method in ("adaptive", "uniform"):
            from .adaptive import decode_tiles
            x = decode_tiles(self)
        else:
            raise ValueError("Unsupported algorithm.")
        return pixels(x, self.arrays.get("alpha"))


@dataclass
class Spectra:
    """Reusable decompositions for one grayscale or three RGB channels."""
    frame: Frame
    triples: list[Factors]
    method: str
    seconds: float

    @property
    def limit(self) -> int:
        return len(self.triples[0][1])

    def summary(self, *, rtol: float | None = None, atol: float = 0.0) -> dict:
        """Report per-channel ranks, marking counts from partial spectra."""
        shape = self.frame.pixels.shape[:2]
        info = [analyze_spectrum(s, shape, rtol=rtol, atol=atol) for _, s, _ in self.triples]
        return dict(method=self.method, rank=[a.rank for a in info],
                    tolerance=[a.tolerance for a in info], partial=info[0].partial,
                    singular_values=[a.singular_values.tolist() for a in info])

    def select(self, k: int, precision: str = "float32") -> Model:
        """Build a rank-k archive model without repeating a decomposition."""
        k = integer(k, 1, self.limit, "Rank")
        # Stack prefix views into the destination precision in one allocation per field.
        dtype = dtype_of(precision)
        sets = [(u[:, :k], s[:k], vt[:k]) for u,s,vt in map(checked_factors,self.triples)]
        arr = {key: np.stack(vals, dtype=dtype, casting="same_kind")
               for key, vals in zip(("u", "s", "vt"), zip(*sets), strict=True)}
        if self.frame.alpha is not None:
            arr["alpha"] = self.frame.alpha
        meta = model_meta(self.frame, "svd", precision, rank=k, solver=self.method, cap=self.limit)
        return Model(meta, arr)


def fit_svd(frame: Frame, method: str = "Exact", cap: int | None = None) -> Spectra:
    """Fit a validated working frame, preserving the application's resource limits."""
    start = perf_counter()
    n = min(frame.pixels.shape[:2])
    if method == "Exact" and n > 1280:
        raise ValueError("Use randomized SVD or resize the shorter edge to 1280 or less.")
    if method == "Randomized" and cap is not None:
        integer(cap, 1, min(n, 384), "Randomized rank cap")
    triples = list(decompose_image(frame.pixels, method, cap))
    return Spectra(frame, triples, method, perf_counter() - start)

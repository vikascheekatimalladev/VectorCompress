"""Real float64 matrix validation and a common numerical rank convention."""
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def as_matrix(matrix: ArrayLike) -> NDArray[np.float64]:
    """Accept finite, nonempty, two-dimensional real data without modifying it."""
    a = np.asarray(matrix)
    if a.ndim != 2 or not a.size or a.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty 2-D real numeric matrix.")
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("Matrix entries must be finite.")
    return a


def singular_values(matrix: ArrayLike) -> NDArray[np.float64]:
    """Compute the descending singular values without allocating singular vectors."""
    return np.linalg.svd(as_matrix(matrix), compute_uv=False)


def _tolerance(value: float, label: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{label} must be a finite nonnegative number.")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite nonnegative number.")
    return value


@dataclass(frozen=True)
class MatrixAnalysis:
    """Rank, dimensions and the precise cutoff applied to this spectrum."""
    shape: tuple[int, int]
    singular_values: NDArray[np.float64]
    rank: int
    tolerance: float
    rtol: float
    atol: float

    @property
    def independent_rows(self) -> int:
        return self.rank

    @property
    def independent_columns(self) -> int:
        return self.rank

    @property
    def partial(self) -> bool:
        return self.singular_values.size < min(self.shape)

    @property
    def nullity(self) -> int | None:
        """A partial spectrum cannot establish the full nullity."""
        return None if self.partial else self.shape[1] - self.rank


def analyze_spectrum(values: ArrayLike, shape: tuple[int, int], *,
                     rtol: float | None = None, atol: float = 0.0) -> MatrixAnalysis:
    """Count values strictly above max(atol, rtol * sigma_max).

    A partial spectrum counts only its supplied directions. Use the original
    matrix shape to keep the default relative tolerance consistent.
    """
    s = np.asarray(values)
    if (not isinstance(shape, (tuple, list)) or len(shape) != 2 or
            any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1
                for n in shape)):
        raise ValueError("Expected positive matrix dimensions (rows, columns).")
    if s.ndim != 1 or s.dtype.kind not in "iuf" or not 1 <= s.size <= min(shape):
        raise ValueError("Supply a nonempty vector of singular values consistent with the shape.")
    s = np.asarray(s, dtype=np.float64)
    if not np.isfinite(s).all() or np.any(s < 0):
        raise ValueError("Singular values must be finite and nonnegative.")
    rel = float(max(shape) * np.finfo(float).eps) if rtol is None else _tolerance(rtol, "rtol")
    absolute = _tolerance(atol, "atol")
    cutoff = max(absolute, rel * float(s.max()))
    if not np.isfinite(cutoff):
        raise ValueError("The numerical cutoff exceeds float64 range.")
    rank = int(np.count_nonzero(s > cutoff))
    return MatrixAnalysis(tuple(shape), s, rank, cutoff, rel, absolute)


def rank_from_singular_values(values: ArrayLike, shape: tuple[int, int], *,
                              rtol: float | None = None, atol: float = 0.0) -> int:
    """Compute the rank from an existing spectrum without another SVD."""
    return analyze_spectrum(values, shape, rtol=rtol, atol=atol).rank


def analyze_matrix(matrix: ArrayLike, *, rtol: float | None = None,
                   atol: float = 0.0) -> MatrixAnalysis:
    """Return dimensions, spectrum, rank and independent row and column counts."""
    values = singular_values(matrix)
    return analyze_spectrum(values, np.shape(matrix), rtol=rtol, atol=atol)


def numerical_rank(matrix: ArrayLike, *, rtol: float | None = None,
                   atol: float = 0.0) -> int:
    """Return the numerical rank of a real matrix using singular values."""
    return analyze_matrix(matrix, rtol=rtol, atol=atol).rank

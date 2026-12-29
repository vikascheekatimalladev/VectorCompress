"""Orthonormal directions and representative original columns are distinct bases."""
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .matrix_analysis import analyze_matrix, analyze_spectrum, as_matrix
from .svd_engine import exact_svd


@dataclass(frozen=True)
class Basis:
    """Basis vectors are columns. Only pivoted QR has original column indices."""
    matrix: NDArray[np.float64]
    tolerance: float
    indices: tuple[int, ...] | None = None

    @property
    def vectors(self) -> tuple[NDArray, ...]:
        return tuple(self.matrix.T)

    @property
    def dimension(self) -> int:
        return self.matrix.shape[1]

    @property
    def count(self) -> int:
        return self.dimension


def svd_basis(matrix: ArrayLike, *, rtol: float | None = None, atol: float = 0.0) -> Basis:
    """Orthonormal basis for the numerical column space from leading left vectors."""
    u, s, _ = exact_svd(matrix)
    info = analyze_spectrum(s, np.shape(matrix), rtol=rtol, atol=atol)
    return Basis(u[:, :info.rank].copy(), info.tolerance)


def _householder_pivots(a: NDArray, rank: int) -> NDArray[np.intp]:
    """NumPy column-pivoted Householder QR, stopping after the requested pivots."""
    # Scale once to avoid overflow in column norms. Each step reflects the
    # largest remaining column onto the first coordinate of the active block.
    work = a / np.abs(a).max()
    order = np.arange(a.shape[1])
    for i in range(rank):
        norms = np.linalg.norm(work[i:, i:], axis=0)
        j = i + int(np.argmax(norms))
        work[:, [i, j]] = work[:, [j, i]]
        order[[i, j]] = order[[j, i]]
        block = work[i:, i:]
        v = block[:, 0].copy()
        length = np.linalg.norm(v)
        if length == 0:
            raise np.linalg.LinAlgError("No independent pivot at this tolerance.")
        v[0] += np.copysign(length, v[0])
        v /= np.linalg.norm(v)
        block -= np.outer(2 * v, v @ block)
    return order[:rank]


def _pivot_indices(a: NDArray, rank: int) -> NDArray[np.intp]:
    """Select original columns for an already computed numerical rank."""
    if not rank:
        return np.empty(0, dtype=np.intp)
    try:
        from scipy.linalg import qr
    except ImportError:
        return _householder_pivots(a, rank)
    _, order = qr(a, mode="r", pivoting=True, check_finite=False)
    return np.asarray(order[:rank], dtype=np.intp)


def qr_basis(matrix: ArrayLike, *, rtol: float | None = None, atol: float = 0.0) -> Basis:
    """Select independent original columns by pivoted QR using the shared SVD rank."""
    a = as_matrix(matrix)
    info = analyze_matrix(a, rtol=rtol, atol=atol)
    ids = _pivot_indices(a, info.rank)
    return Basis(a[:, ids], info.tolerance, tuple(map(int, ids)))

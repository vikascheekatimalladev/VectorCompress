"""Fundamental subspaces of a finite real matrix in a common numerical convention."""
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .matrix_analysis import analyze_spectrum, as_matrix
from .svd_engine import exact_svd


@dataclass(frozen=True)
class Subspaces:
    """All three bases store orthonormal vectors as columns."""
    column_basis: NDArray[np.float64]
    row_basis: NDArray[np.float64]
    null_basis: NDArray[np.float64]
    singular_values: NDArray[np.float64]
    tolerance: float

    @property
    def rank(self) -> int:
        return self.column_basis.shape[1]

    @property
    def nullity(self) -> int:
        return self.null_basis.shape[1]

    @property
    def rank_nullity_verified(self) -> bool:
        return self.rank == self.row_basis.shape[1] and self.rank + self.nullity == self.row_basis.shape[0]


def analyze_subspaces(matrix: ArrayLike, *, rtol: float | None = None,
                      atol: float = 0.0) -> Subspaces:
    """Compute column, row and right nullspace bases in a single SVD.

    Wide matrices require the complete right singular basis. Tall matrices
    already have it in the reduced SVD, avoiding an unnecessary m by m U.
    """
    a = as_matrix(matrix)
    m, n = a.shape
    u, s, vt = exact_svd(a, full_matrices=n > m)
    info = analyze_spectrum(s, a.shape, rtol=rtol, atol=atol)
    r = info.rank
    return Subspaces(u[:, :r].copy(), vt[:r].T, vt[r:].T, s, info.tolerance)

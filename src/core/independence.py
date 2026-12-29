"""Classify column independence and explain each proposed redundancy numerically."""
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .basis_engine import qr_basis
from .matrix_analysis import as_matrix


@dataclass(frozen=True)
class IndependenceAnalysis:
    """Column j of coefficients reconstructs redundant_columns[j] in pivot order."""
    independent_columns: tuple[int, ...]
    redundant_columns: tuple[int, ...]
    coefficients: NDArray[np.float64]
    residuals: NDArray[np.float64]
    residual_limits: NDArray[np.float64]
    tolerance: float

    @property
    def rank(self) -> int:
        return len(self.independent_columns)

    @property
    def independent(self) -> bool:
        return not self.redundant_columns

    @property
    def verified(self) -> NDArray[np.bool_]:
        """One flag per proposed least-squares relationship."""
        return self.residuals <= self.residual_limits

    @property
    def dependent(self) -> bool:
        """Use the same rank test as independent. Check verified separately."""
        return not self.independent


def analyze_independence(matrix: ArrayLike, *, rtol: float | None = None,
                         atol: float = 0.0) -> IndependenceAnalysis:
    """Fit nonpivot columns against a pivoted subset using least squares.

    A relationship b ≈ Bc has coefficient vector (-c, 1). Test its residual
    against the rank cutoff times the norm of that vector, so scaling the
    relationship cannot change the decision. Check verified for each column.
    """
    a = as_matrix(matrix)
    basis = qr_basis(a, rtol=rtol, atol=atol)
    ids = basis.indices or ()
    chosen = set(ids)
    missing = tuple(j for j in range(a.shape[1]) if j not in chosen)
    targets = a[:, missing]
    if missing and ids:
        coeff = np.linalg.lstsq(basis.matrix, targets, rcond=None)[0]
    else:
        coeff = np.zeros((len(ids), len(missing)))
    residuals = np.hypot.reduce(targets - basis.matrix @ coeff, axis=0)
    limits = basis.tolerance * np.hypot.reduce(coeff, axis=0, initial=1.0)
    return IndependenceAnalysis(ids, missing, coeff, residuals, limits, basis.tolerance)

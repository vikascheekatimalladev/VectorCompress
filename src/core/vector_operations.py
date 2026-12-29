"""Real vector operations for the playground. Collections use vectors as columns."""
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike

from .matrix_analysis import as_matrix

MAX_DIM = 20


def vector(values: ArrayLike) -> np.ndarray:
    """Return a finite real vector within the playground's numerical limits."""
    x = np.asarray(values)
    if x.ndim != 1 or not 1 <= x.size <= MAX_DIM or x.dtype.kind not in "iuf":
        raise ValueError(f"Enter a vector of 1–{MAX_DIM} real coordinates.")
    x = x.astype(np.float64,copy=False)
    if not np.isfinite(x).all() or np.abs(x).max() > 1e8:
        raise ValueError("Use finite coordinates with magnitude at most 100,000,000.")
    return x


def _pair(u: ArrayLike, v: ArrayLike) -> tuple[np.ndarray,np.ndarray]:
    a,b = vector(u),vector(v)
    if a.shape != b.shape:
        raise ValueError("Both vectors must have the same dimension.")
    return a,b


def add(u: ArrayLike, v: ArrayLike) -> np.ndarray:
    a,b = _pair(u,v)
    return a+b


def subtract(u: ArrayLike, v: ArrayLike) -> np.ndarray:
    a,b = _pair(u,v)
    return a-b


def scale(u: ArrayLike, scalar: float) -> np.ndarray:
    if (isinstance(scalar,bool) or not isinstance(scalar,Real)
            or not -1e8 <= scalar <= 1e8):
        raise ValueError("Use a finite scalar of magnitude at most 100,000,000.")
    return vector(u)*scalar


def dot(u: ArrayLike, v: ArrayLike) -> float:
    a,b = _pair(u,v)
    return float(a@b)


def norm(u: ArrayLike) -> float:
    return float(np.hypot.reduce(vector(u)))


def distance(u: ArrayLike, v: ArrayLike) -> float:
    return float(np.hypot.reduce(subtract(u,v)))


def projection(v: ArrayLike, onto: ArrayLike) -> np.ndarray:
    """Project v onto the direction supplied by onto. Zero has no direction."""
    a,b = _pair(v,onto)
    length = norm(b)
    if length == 0:
        raise ValueError("Projection onto a zero direction is undefined.")
    unit = b/length
    return (a@unit)*unit


def angle_degrees(u: ArrayLike, v: ArrayLike) -> float:
    """Return the smaller angle in degrees, using normalized vectors for stability."""
    a,b = _pair(u,v)
    la,lb = norm(a),norm(b)
    if not la or not lb:
        raise ValueError("The angle is undefined when either vector is zero.")
    uhat, vhat = a/la, b/lb
    cosine = float(np.clip(uhat@vhat,-1.,1.))
    if abs(cosine) > 1.-1e-8:
        # arccos loses precision near parallel and antiparallel directions.
        angle = 2*np.arctan2(np.linalg.norm(uhat-vhat),np.linalg.norm(uhat+vhat))
        return float(np.degrees(angle))
    return float(np.degrees(np.arccos(cosine)))


def column_matrix(vectors: ArrayLike) -> np.ndarray:
    """Stack a sequence [v1, v2, ...] into the analysis matrix [v1 | v2 | ...]."""
    if not isinstance(vectors,(tuple,list,np.ndarray)) or np.ndim(vectors) != 2:
        raise ValueError("Enter a collection of equal-length vectors.")
    if not 1 <= len(vectors) <= MAX_DIM:
        raise ValueError("Choose between 1 and 20 vectors.")
    return np.column_stack([vector(v) for v in vectors])


def linear_combination(matrix: ArrayLike, coefficients: ArrayLike) -> np.ndarray:
    """Apply one coefficient per matrix column."""
    a,weights = as_matrix(matrix),vector(coefficients)
    if max(a.shape)>MAX_DIM or a.shape[1] != len(weights) or np.abs(a).max()>1e8:
        raise ValueError("Use a matrix up to 20 × 20 and one coefficient per column.")
    return a@weights


def operations(u: ArrayLike, v: ArrayLike, scalar: float = 2.0) -> dict:
    """Keep defined calculations usable when one of the directions vanishes."""
    a,b = _pair(u,v)
    lengths = norm(a),norm(b)
    return dict(sum=add(a,b),difference=subtract(a,b),scaled=scale(a,scalar),
                dot=dot(a,b),norm_u=lengths[0],norm_v=lengths[1],distance=distance(a,b),
                projection=projection(b,a) if lengths[0] else None,
                angle=angle_degrees(a,b) if all(lengths) else None)

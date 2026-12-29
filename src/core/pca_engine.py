"""PCA on observations in rows, with common geometry for the existing v1 decoder."""
from dataclasses import dataclass
from numbers import Real
from time import perf_counter

import numpy as np

from .images import Frame, integer
from .matrix_analysis import analyze_spectrum, as_matrix
from .patch_extractor import MAX_PATCH_VALUES, MAX_PATCHES, PatchDataset, PatchGrid, extract_patches
from .svd_engine import Model, dtype_of, model_meta


def patch_shape(c, h, w, p):
    """Preserve the version 1 file limits, independently of studio patch sizes."""
    integer(p,2,16,"Patch side")
    grid = PatchGrid(c,h,w,p)
    if grid.count < 2:
        raise ValueError("PCA requires at least two patches. Choose a smaller patch size.")
    return grid.rows, grid.columns, grid.count, grid.features


def center_features(matrix) -> tuple[np.ndarray,np.ndarray]:
    """Mean-centre each feature in float64, without scaling its variance."""
    x = as_matrix(matrix)
    if x.shape[0] < 2:
        raise ValueError("PCA requires at least two observations. Choose a smaller patch size.")
    if x.shape[0] > MAX_PATCHES or x.size > MAX_PATCH_VALUES or x.shape[1] > 3072:
        raise ValueError("The feature matrix exceeds the PCA working limits.")
    if np.abs(x).max() > 1e100:
        raise ValueError("Reduce the magnitude of the feature values before PCA.")
    mean = x.mean(axis=0)
    constant = np.ptp(x,axis=0) == 0
    mean[constant] = x[0,constant]
    return x-mean, mean


@dataclass(frozen=True)
class PCAFit:
    """Right directions are rows of axes. Scores and variances share their order."""
    mean: np.ndarray
    axes: np.ndarray
    scores: np.ndarray
    singular_values: np.ndarray
    explained_variance: np.ndarray
    ratios: np.ndarray
    rank: int
    tolerance: float
    solver: str

    @property
    def bound(self) -> int:
        return len(self.singular_values)

    @property
    def cumulative(self) -> np.ndarray:
        values = np.minimum(np.cumsum(self.ratios),1.0)
        if self.rank and np.isclose(values[self.rank-1],1.0,atol=1e-14,rtol=1e-14):
            values[self.rank-1:] = 1.0
        return values

    @property
    def error_curve(self) -> np.ndarray:
        """Ideal mean squared error over padded features for k=0 through the bound."""
        squared = self.singular_values**2
        return np.r_[np.cumsum(squared[::-1])[::-1],0.] / (len(self.scores)*len(self.mean))

    def select_target(self, fraction: float) -> int | None:
        """Return the smallest prefix attaining a requested variance fraction."""
        if isinstance(fraction,bool) or not isinstance(fraction,Real) or not 0 <= fraction <= 1:
            raise ValueError("Choose a finite variance fraction between zero and one.")
        if fraction == 0:
            return 0
        if not self.rank:
            return None
        if fraction == 1 and self.cumulative[self.rank-1] == 1:
            return self.rank
        available = np.flatnonzero(self.cumulative[:self.rank] >= fraction)
        return int(available[0]+1) if available.size else None

    def project(self, observations, k: int) -> np.ndarray:
        x = as_matrix(observations)
        k = integer(k,0,self.bound,"Components")
        if x.shape[1] != len(self.mean):
            raise ValueError("Feature count does not match the fitted mean.")
        return (x-self.mean) @ self.axes[:k].T

    def inverse_transform(self, scores) -> np.ndarray:
        z = np.asarray(scores)
        if (z.ndim != 2 or not len(z) or z.shape[1] > self.bound
                or z.dtype.kind not in "iuf" or not np.isfinite(z).all()):
            raise ValueError("Expected finite scores compatible with this fit.")
        return z @ self.axes[:z.shape[1]] + self.mean

    def reconstruct(self, k: int) -> np.ndarray:
        k = integer(k,0,self.bound,"Components")
        return self.inverse_transform(self.scores[:,:k])


def fit_matrix(matrix, solver: str = "SVD", *, rtol: float | None = None,
               atol: float = 0.0) -> PCAFit:
    """Compute the full centred spectrum up to min(n−1,p) using either exact solver."""
    if solver not in ("SVD","scikit-learn"):
        raise ValueError("Choose SVD or scikit-learn.")
    x = as_matrix(matrix)
    centered, mean = center_features(x)
    n,p = x.shape
    count = min(n-1,p)
    if solver == "scikit-learn":
        try:
            from sklearn.decomposition import PCA
        except ImportError as exc:
            raise ValueError("Install scikit-learn for this solver, or choose SVD.") from exc
    if not np.any(centered):
        # Constant observations have no identifiable principal directions.
        axes = np.eye(count,p)
        s = np.zeros(count)
    elif solver == "SVD":
        u, s, vt = np.linalg.svd(centered,full_matrices=False)
        del u
        s, axes = s[:count], vt[:count]
    else:
        fitted = PCA(n_components=count,svd_solver="full",whiten=False).fit(x)
        mean, s, axes = fitted.mean_, fitted.singular_values_, fitted.components_
        np.subtract(x,mean,out=centered)
    info = analyze_spectrum(s,(n,p),rtol=rtol,atol=atol)
    scores = centered @ axes.T
    variance = s**2/(n-1)
    total = float(variance.sum())
    ratios = variance/total if total else np.zeros_like(variance)
    return PCAFit(mean,axes,scores,s,variance,ratios,info.rank,info.tolerance,solver)


@dataclass
class Patches:
    frame: Frame
    data: PatchDataset
    fit: PCAFit
    seconds: float
    preview: object | None = None

    @property
    def side(self):
        return self.data.grid.side

    @property
    def mean(self):
        return self.fit.mean

    @property
    def axes(self):
        return self.fit.axes

    @property
    def scores(self):
        return self.fit.scores

    @property
    def ratios(self):
        return self.fit.ratios

    @property
    def limit(self):
        """Legacy archive cap. The analysis studio can use the full numerical rank."""
        return min(128,self.fit.bound)

    def select(self, k: int, precision="float32") -> Model:
        """Use the existing v1 representation only within its original bounds."""
        patch_shape(*self.frame.channels.shape,self.side)
        k = integer(k,1,self.limit,"Components")
        dt = dtype_of(precision)
        a = dict(mean=self.mean.astype(dt),axes=self.axes[:k].astype(dt),
                 scores=self.scores[:,:k].astype(dt))
        if self.frame.alpha is not None:
            a["alpha"] = self.frame.alpha
        return Model(model_meta(self.frame,"pca",precision,side=self.side,components=k),a)

    def reconstruct(self, k: int, precision: str = "float64") -> Frame:
        """Reproject cached scores, reverse centering and trim all padded margins."""
        k = integer(k,0,self.fit.bound,"Components")
        dt = dtype_of(precision)
        rows = self.scores[:,:k].astype(dt,copy=False) @ self.axes[:k].astype(dt,copy=False)
        rows += self.mean.astype(dt,copy=False)
        return self.data.reassemble(rows)


def fit_pca(frame: Frame, side: int = 8, *, padding: str = "reflect",
            solver: str = "SVD") -> Patches:
    start = perf_counter()
    data = extract_patches(frame,side,padding=padding)
    result = fit_matrix(data.matrix,solver)
    return Patches(frame,data,result,perf_counter()-start)


def decode_patches(model: Model):
    """Recover v1 PCA rows using only the stored means, axes and coordinates."""
    m,a = model.meta,model.arrays
    grid = PatchGrid(m["channels"],m["height"],m["width"],m["params"]["side"])
    return grid.channels_from_rows(a["scores"]@a["axes"]+a["mean"])

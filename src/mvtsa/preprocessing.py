"""Preprocessing of multivariate time series.

Normalization, resampling, missing values, smoothing and derivatives, lag
(Hankel) embedding used by dynamic PCA, delay-coordinate embedding with lag
and dimension selection, and a linear Kalman filter / RTS smoother for
model-based state estimation before segmentation (Feil et al., 2005).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from ._base import as_collection, as_series

__all__ = [
    "zscore",
    "minmax",
    "robust_scale",
    "Standardizer",
    "resample",
    "resample_collection",
    "fill_missing",
    "moving_average",
    "smooth",
    "derivative",
    "keogh_derivative",
    "dynamize",
    "delay_embedding",
    "ami_lag",
    "false_nearest_neighbors",
    "kalman_smoother",
    "detrend",
]


def _eps_div(a, b):
    b = np.where(np.abs(b) < 1e-12, 1.0, b)
    return a / b


def zscore(X, axis: int = 0) -> np.ndarray:
    """Z-normalize every variable (zero mean, unit standard deviation).

    Constant variables become zero instead of NaN.

    >>> zscore([1.0, 2.0, 3.0]).ravel().round(3).tolist()
    [-1.225, 0.0, 1.225]
    """
    A = as_series(X)
    return _eps_div(A - A.mean(axis, keepdims=True), A.std(axis, keepdims=True))


def minmax(X, feature_range=(0.0, 1.0)) -> np.ndarray:
    """Scale every variable to ``feature_range``."""
    A = as_series(X)
    lo, hi = A.min(0, keepdims=True), A.max(0, keepdims=True)
    a, b = feature_range
    return a + (b - a) * _eps_div(A - lo, hi - lo)


def robust_scale(X) -> np.ndarray:
    """Center by the median and scale by the interquartile range."""
    A = as_series(X)
    q1, med, q3 = np.percentile(A, [25, 50, 75], axis=0, keepdims=True)
    return _eps_div(A - med, q3 - q1)


class Standardizer:
    """Fit-once, apply-many standardization (for pipelines and deployment).

    The mean and scale are learned on a reference series or collection and
    applied unchanged to new data, as required when a segmenter or a drift
    monitor runs on a stream.

    Parameters
    ----------
    method : {"zscore", "minmax", "robust", "center"}
    """

    def __init__(self, method: str = "zscore"):
        self.method = method

    def fit(self, X, y=None):
        data = np.vstack(as_collection(X)) if not _is_single(X) else as_series(X)
        if self.method == "zscore":
            self.loc_, self.scale_ = data.mean(0), data.std(0)
        elif self.method == "minmax":
            self.loc_, self.scale_ = data.min(0), data.max(0) - data.min(0)
        elif self.method == "robust":
            q1, med, q3 = np.percentile(data, [25, 50, 75], axis=0)
            self.loc_, self.scale_ = med, q3 - q1
        elif self.method == "center":
            self.loc_, self.scale_ = data.mean(0), np.ones(data.shape[1])
        else:
            raise ValueError(f"unknown method {self.method!r}")
        self.scale_ = np.where(np.abs(self.scale_) < 1e-12, 1.0, self.scale_)
        self.n_features_in_ = data.shape[1]
        return self

    def transform(self, X):
        if _is_single(X):
            return (as_series(X) - self.loc_) / self.scale_
        return [(x - self.loc_) / self.scale_ for x in as_collection(X)]

    def inverse_transform(self, X):
        if _is_single(X):
            return as_series(X) * self.scale_ + self.loc_
        return [x * self.scale_ + self.loc_ for x in as_collection(X)]

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)

    def get_params(self, deep=True):
        return {"method": self.method}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self


def _is_single(X) -> bool:
    if isinstance(X, np.ndarray):
        return X.ndim <= 2
    if hasattr(X, "to_numpy"):
        return True
    if isinstance(X, list | tuple) and len(X) and np.isscalar(X[0]):
        return True
    return False


def resample(X, length: int, kind: str = "linear") -> np.ndarray:
    """Resample a series to ``length`` samples by interpolation over [0, 1]."""
    A = as_series(X)
    T = A.shape[0]
    if T == length:
        return A.copy()
    t_old = np.linspace(0.0, 1.0, T)
    t_new = np.linspace(0.0, 1.0, length)
    if kind == "linear":
        return np.column_stack([np.interp(t_new, t_old, A[:, j]) for j in range(A.shape[1])])
    from scipy.interpolate import interp1d

    return interp1d(t_old, A, axis=0, kind=kind)(t_new)


def resample_collection(data, length: int | str = "mean", kind: str = "linear") -> np.ndarray:
    """Resample every series of a collection to a common length.

    ``length`` may be an int or ``"mean"``, ``"max"``, ``"min"``. Returns a
    3-D array ``(N, length, n)``. (Bankó, 2015, interpolated the AUSLAN and
    SVC2004 data to their average length before lock-step comparison.)
    """
    C = as_collection(data)
    if isinstance(length, str):
        lens = [len(x) for x in C]
        length = int(round({"mean": np.mean, "max": np.max, "min": np.min}[length](lens)))
    return np.stack([resample(x, length, kind) for x in C])


def fill_missing(X, method: str = "linear") -> np.ndarray:
    """Fill NaN values column-wise by ``"linear"`` interpolation, ``"ffill"``
    (last observation carried forward) or ``"mean"``."""
    A = as_series(X, allow_nan=True).copy()
    T = A.shape[0]
    t = np.arange(T)
    for j in range(A.shape[1]):
        col = A[:, j]
        bad = ~np.isfinite(col)
        if not bad.any():
            continue
        if bad.all():
            col[:] = 0.0
            continue
        if method == "linear":
            col[bad] = np.interp(t[bad], t[~bad], col[~bad])
        elif method == "ffill":
            idx = np.where(~bad, t, 0)
            np.maximum.accumulate(idx, out=idx)
            first = np.flatnonzero(~bad)[0]
            idx[:first] = first
            col[:] = col[idx]
        elif method == "mean":
            col[bad] = col[~bad].mean()
        else:
            raise ValueError(f"unknown method {method!r}")
    return A


def moving_average(X, window: int) -> np.ndarray:
    """Centered moving average (edges use the available samples)."""
    A = as_series(X)
    return ndimage.uniform_filter1d(A, size=max(1, int(window)), axis=0, mode="nearest")


def smooth(X, method: str = "savgol", window: int = 11, order: int = 2, sigma: float = 2.0) -> np.ndarray:
    """Smooth every variable: ``"savgol"`` (Savitzky--Golay), ``"gaussian"``
    or ``"moving"`` average."""
    A = as_series(X)
    if method == "savgol":
        w = int(window) | 1
        w = min(w, A.shape[0] - (1 - A.shape[0] % 2))
        if w <= order:
            return A.copy()
        return signal.savgol_filter(A, w, order, axis=0, mode="interp")
    if method == "gaussian":
        return ndimage.gaussian_filter1d(A, sigma=sigma, axis=0, mode="nearest")
    if method == "moving":
        return moving_average(A, window)
    raise ValueError(f"unknown method {method!r}")


def derivative(X, order: int = 1, method: str = "gradient", window: int = 11) -> np.ndarray:
    """First or second derivative per sample (``"gradient"`` = central
    differences, ``"savgol"`` = Savitzky--Golay derivative filter)."""
    A = as_series(X)
    if method == "savgol":
        w = int(window) | 1
        w = min(w, A.shape[0] - (1 - A.shape[0] % 2))
        return signal.savgol_filter(A, w, max(order + 1, 2), deriv=order, axis=0, mode="interp")
    D = A
    for _ in range(order):
        D = np.gradient(D, axis=0)
    return D


def keogh_derivative(X) -> np.ndarray:
    """Derivative estimate of Keogh and Pazzani (2001) used by derivative DTW:
    ``d_t = ((x_t - x_{t-1}) + (x_{t+1} - x_{t-1}) / 2) / 2``; the end values
    copy their neighbours."""
    A = as_series(X)
    if A.shape[0] < 3:
        return np.zeros_like(A)
    D = np.empty_like(A)
    D[1:-1] = ((A[1:-1] - A[:-2]) + (A[2:] - A[:-2]) / 2.0) / 2.0
    D[0], D[-1] = D[1], D[-2]
    return D


def dynamize(X, lags: int) -> np.ndarray:
    """Lag-extended data matrix of dynamic PCA (Ku, Storer and Georgakis, 1995).

    Row ``k`` is ``[x(k), x(k-1), ..., x(k-l)]``; the result has ``T - l``
    rows and ``n (l + 1)`` columns. Row ``k`` of the result corresponds to
    sample ``k + l`` of ``X``.

    >>> dynamize(np.arange(5.0), 2).tolist()
    [[2.0, 1.0, 0.0], [3.0, 2.0, 1.0], [4.0, 3.0, 2.0]]
    """
    A = as_series(X)
    lags = int(lags)
    if lags <= 0:
        return A.copy()
    T = A.shape[0]
    if T <= lags:
        raise ValueError("series shorter than the number of lags")
    return np.hstack([A[lags - k:T - k] for k in range(lags + 1)])


def delay_embedding(x, dim: int, tau: int = 1) -> np.ndarray:
    """Delay-coordinate embedding of a univariate series (Takens):
    rows ``[x(t), x(t+tau), ..., x(t+(dim-1)tau)]``."""
    v = as_series(x)[:, 0]
    N = len(v) - (dim - 1) * tau
    if N <= 0:
        raise ValueError("series too short for this embedding")
    return np.column_stack([v[i * tau:i * tau + N] for i in range(dim)])


def ami_lag(x, max_lag: int = 50, bins: int = 16) -> int:
    """Embedding delay at the first minimum of the average mutual information
    (Fraser and Swinney, 1986)."""
    v = as_series(x)[:, 0]
    max_lag = min(max_lag, len(v) // 2)
    ami = []
    for lag in range(1, max_lag + 1):
        a, b = v[:-lag], v[lag:]
        h, _, _ = np.histogram2d(a, b, bins=bins)
        p = h / h.sum()
        pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
        nz = p > 0
        ami.append(float((p[nz] * np.log(p[nz] / (pa @ pb)[nz])).sum()))
    ami = np.array(ami)
    for i in range(1, len(ami) - 1):
        if ami[i] < ami[i - 1] and ami[i] <= ami[i + 1]:
            return i + 1
    return int(np.argmin(ami)) + 1


def false_nearest_neighbors(x, tau: int, max_dim: int = 10, rtol: float = 15.0, atol: float = 2.0) -> tuple[int, np.ndarray]:
    """Embedding dimension by the false nearest neighbour method of Kennel,
    Brown and Abarbanel (1992). Returns the selected dimension and the
    fraction of false neighbours for ``dim = 1..max_dim``."""
    from scipy.spatial import cKDTree

    v = as_series(x)[:, 0]
    sd = v.std() or 1.0
    frac = []
    for d in range(1, max_dim + 1):
        E = delay_embedding(v, d + 1, tau)
        Y = E[:, :d]
        tree = cKDTree(Y)
        dist, idx = tree.query(Y, k=2)
        dist, idx = dist[:, 1], idx[:, 1]
        extra = np.abs(E[:, d] - E[idx, d])
        dist = np.where(dist < 1e-12, 1e-12, dist)
        crit1 = extra / dist > rtol
        crit2 = np.sqrt(dist**2 + extra**2) / sd > atol
        frac.append(float(np.mean(crit1 | crit2)))
    frac = np.array(frac)
    below = np.flatnonzero(frac < 0.01)
    dim = int(below[0] + 1) if len(below) else int(np.argmin(frac) + 1)
    return dim, frac


def kalman_smoother(Y, A, C, Q, R, x0=None, P0=None, B=None, U=None, smooth: bool = True):
    """Linear Kalman filter and Rauch--Tung--Striebel smoother.

    Model: ``x(k+1) = A x(k) + B u(k) + w``, ``y(k) = C x(k) + v`` with
    ``w ~ N(0, Q)``, ``v ~ N(0, R)``. Returns the (smoothed) state estimates
    ``(T, n_x)`` and their covariances ``(T, n_x, n_x)``. State estimates of
    a first-principles model are a better basis for segmentation than raw,
    noisy measurements (Feil, Abonyi, Németh and Árva, 2005).
    """
    Yv = as_series(Y)
    A, C, Q, R = (np.atleast_2d(np.asarray(m, float)) for m in (A, C, Q, R))
    T, nx = Yv.shape[0], A.shape[0]
    x = np.zeros(nx) if x0 is None else np.asarray(x0, float)
    P = np.eye(nx) if P0 is None else np.atleast_2d(np.asarray(P0, float))
    Uv = None if U is None else as_series(U)
    Bm = None if B is None else np.atleast_2d(np.asarray(B, float))
    xf = np.zeros((T, nx))
    Pf = np.zeros((T, nx, nx))
    xp_all = np.zeros((T, nx))
    Pp_all = np.zeros((T, nx, nx))
    for k in range(T):
        xp = A @ x if k else x
        if k and Bm is not None and Uv is not None:
            xp = xp + Bm @ Uv[k - 1]
        Pp = A @ P @ A.T + Q if k else P
        S = C @ Pp @ C.T + R
        K = Pp @ C.T @ np.linalg.solve(S, np.eye(S.shape[0]))
        x = xp + K @ (Yv[k] - C @ xp)
        P = (np.eye(nx) - K @ C) @ Pp
        xf[k], Pf[k], xp_all[k], Pp_all[k] = x, P, xp, Pp
    if not smooth:
        return xf, Pf
    xs, Ps = xf.copy(), Pf.copy()
    for k in range(T - 2, -1, -1):
        G = Pf[k] @ A.T @ np.linalg.pinv(Pp_all[k + 1])
        xs[k] = xf[k] + G @ (xs[k + 1] - xp_all[k + 1])
        Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp_all[k + 1]) @ G.T
    return xs, Ps


def detrend(X, order: int = 1) -> np.ndarray:
    """Remove a polynomial trend of the given order from every variable."""
    A = as_series(X)
    t = np.linspace(-1.0, 1.0, A.shape[0])
    V = np.vander(t, order + 1)
    coef, *_ = np.linalg.lstsq(V, A, rcond=None)
    return A - V @ coef

"""Distances between whole time series and distance matrices of collections.

Lock-step measures (Euclidean, Manhattan, Chebyshev, correlation, cosine),
PCA similarity factors of whole series (Krzanowski, eigenvalue-weighted,
Eros) and every elastic measure of :mod:`mvtsa.warping` are available by
name through :func:`get_distance`; :func:`pairwise_distances` builds the
distance matrix of a collection (in parallel if ``n_jobs`` is set), which
is the input of the distance-based clustering, retrieval and evaluation
functions of the package.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ._base import as_collection, as_series
from .representation.pca_models import PCAModel, eros_similarity, eros_weights

__all__ = ["euclidean", "manhattan", "chebyshev", "correlation_distance", "cosine_distance", "pca_distance",
           "DISTANCES", "get_distance", "pairwise_distances", "is_elastic"]


def _lockstep(x, y):
    X, Y = as_series(x), as_series(y)
    if X.shape != Y.shape:
        raise ValueError("lock-step distances need series of equal shape (resample them first)")
    return X, Y


def euclidean(x, y) -> float:
    X, Y = _lockstep(x, y)
    return float(np.linalg.norm(X - Y))


def manhattan(x, y) -> float:
    X, Y = _lockstep(x, y)
    return float(np.abs(X - Y).sum())


def chebyshev(x, y) -> float:
    X, Y = _lockstep(x, y)
    return float(np.abs(X - Y).max())


def correlation_distance(x, y) -> float:
    """:math:`1-r` of the flattened (multivariate) series."""
    X, Y = _lockstep(x, y)
    a, b = X.ravel() - X.mean(), Y.ravel() - Y.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(1.0 - a @ b / den) if den > 0 else 0.0


def cosine_distance(x, y) -> float:
    X, Y = _lockstep(x, y)
    den = np.linalg.norm(X) * np.linalg.norm(Y)
    return float(1.0 - np.sum(X * Y) / den) if den > 0 else 0.0


def pca_distance(x, y, n_components=2, kind: str = "krzanowski") -> float:
    """:math:`1-s` with a PCA similarity factor of the two whole series
    (no time alignment; series may have different lengths)."""
    a = PCAModel(n_components, scale=False).fit(x)
    b = PCAModel(n_components, scale=False).fit(y)
    if kind == "eros":
        return 1.0 - eros_similarity(a.all_components_, b.all_components_, eros_weights([a.eigenvalues_, b.eigenvalues_]))
    return 1.0 - a.similarity(b, kind)


def _elastic(name):
    def f(x, y, **kw):
        from . import warping

        return getattr(warping, name)(x, y, **kw)

    f.__name__ = name
    return f


DISTANCES: dict[str, Callable] = {
    "euclidean": euclidean,
    "manhattan": manhattan,
    "chebyshev": chebyshev,
    "correlation": correlation_distance,
    "cosine": cosine_distance,
    "pca": pca_distance,
    "dtw": _elastic("dtw"),
    "dtw_i": _elastic("dtw_independent"),
    "ddtw": _elastic("ddtw"),
    "wdtw": _elastic("wdtw"),
    "adtw": _elastic("adtw"),
    "shape_dtw": _elastic("shape_dtw"),
    "soft_dtw": _elastic("soft_dtw_divergence"),
    "lcss": _elastic("lcss"),
    "edr": _elastic("edr"),
    "erp": _elastic("erp"),
    "twed": _elastic("twed"),
    "msm": _elastic("msm"),
    "sbd": _elastic("sbd"),
}

_ELASTIC = {"dtw", "dtw_i", "ddtw", "wdtw", "adtw", "shape_dtw", "soft_dtw", "lcss", "edr", "erp", "twed", "msm", "sbd",
            "pca"}


def is_elastic(metric) -> bool:
    """Whether a named metric accepts series of different lengths."""
    return isinstance(metric, str) and metric in _ELASTIC


def get_distance(metric) -> Callable:
    """Distance function from a name (see ``DISTANCES``) or a callable."""
    if callable(metric):
        return metric
    if metric not in DISTANCES:
        raise ValueError(f"unknown metric {metric!r}; choose from {sorted(DISTANCES)}")
    return DISTANCES[metric]


def pairwise_distances(X, Y=None, metric="dtw", n_jobs: int | None = None, **kwargs) -> np.ndarray:
    """Distance matrix of a collection (or between two collections).

    Parameters
    ----------
    X, Y : collections
    metric : name, callable ``f(x, y, **kwargs)``, or an object with a
        ``pairwise`` method (e.g. a fitted :class:`~mvtsa.warping.CBDTW`).
    n_jobs : int, optional
        Parallel workers (joblib) for the rows.

    Examples
    --------
    >>> C = [np.sin(np.linspace(0, 3, 30)), np.sin(np.linspace(0.2, 3.2, 35))]
    >>> pairwise_distances(C, metric="dtw").shape
    (2, 2)
    """
    if hasattr(metric, "pairwise"):
        return metric.pairwise(X, Y)
    A = as_collection(X)
    B = A if Y is None else as_collection(Y)
    f = get_distance(metric)
    sym = Y is None

    def row(i):
        j0 = i + 1 if sym else 0
        return [(j, f(A[i], B[j], **kwargs)) for j in range(j0, len(B))]

    if n_jobs and n_jobs != 1:
        from joblib import Parallel, delayed

        rows = Parallel(n_jobs=n_jobs)(delayed(row)(i) for i in range(len(A)))
    else:
        rows = [row(i) for i in range(len(A))]
    D = np.zeros((len(A), len(B)))
    for i, r in enumerate(rows):
        for j, v in r:
            D[i, j] = v
            if sym:
                D[j, i] = v
    return D

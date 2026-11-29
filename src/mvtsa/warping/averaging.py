"""Averaging under time warping.

* :func:`dba` -- DTW barycenter averaging (Petitjean, Ketterlin and
  Gançarski, 2011): iteratively align every series to the current average
  and replace each sample of the average by the mean of the samples aligned
  to it;
* :func:`soft_dtw_barycenter` -- the barycenter minimizing the sum of
  soft-DTW values, by gradient descent with the expected alignment
  matrices (Cuturi and Blondel, 2017);
* :func:`medoid` -- the series with the smallest sum of distances.
"""

from __future__ import annotations

import numpy as np

from .._base import as_collection, as_series
from . import _dp
from .dtw import dtw, dtw_path, local_cost_matrix, window_mask

__all__ = ["medoid", "dba", "soft_dtw_barycenter"]


def medoid(collection, metric=dtw, return_index: bool = False, **kwargs):
    """Medoid of a collection under any distance function."""
    C = as_collection(collection)
    n = len(C)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = metric(C[i], C[j], **kwargs)
    k = int(np.argmin(D.sum(1)))
    return (C[k], k) if return_index else C[k]


def dba(collection, n_iter: int = 15, init=None, length: int | None = None, window=None, weights=None,
        tol: float = 1e-6) -> np.ndarray:
    """DTW barycenter averaging of a (multivariate) collection.

    Parameters
    ----------
    init : array, optional
        Initial average (default: the medoid).
    length : int, optional
        Length of the average (resampled initial average).
    window : DTW window.
    weights : array, optional
        Weights of the series (weighted DBA).
    """
    C = as_collection(collection)
    w = np.ones(len(C)) if weights is None else np.asarray(weights, float)
    avg = medoid(C) if init is None else as_series(init)
    if length is not None and len(avg) != length:
        from ..preprocessing import resample

        avg = resample(avg, length)
    avg = avg.copy()
    prev = np.inf
    for _ in range(n_iter):
        acc = np.zeros_like(avg)
        cnt = np.zeros(len(avg))
        total = 0.0
        for wi, x in zip(w, C, strict=True):
            r = dtw_path(avg, x, window=window)
            total += wi * r.distance
            np.add.at(acc, r.path[:, 0], wi * x[r.path[:, 1]])
            np.add.at(cnt, r.path[:, 0], wi)
        avg = acc / np.maximum(cnt, 1e-12)[:, None]
        if abs(prev - total) <= tol * max(1.0, prev):
            break
        prev = total
    return avg


def soft_dtw_barycenter(collection, gamma: float = 1.0, init=None, length: int | None = None, max_iter: int = 100,
                        weights=None) -> np.ndarray:
    """Soft-DTW barycenter by L-BFGS on the average's samples."""
    from scipy.optimize import minimize

    C = as_collection(collection)
    w = np.ones(len(C)) / len(C) if weights is None else np.asarray(weights, float) / np.sum(weights)
    Z0 = (medoid(C) if init is None else as_series(init)).copy()
    if length is not None and len(Z0) != length:
        from ..preprocessing import resample

        Z0 = resample(Z0, length)
    shape = Z0.shape

    def fg(z):
        Z = z.reshape(shape)
        val = 0.0
        grad = np.zeros_like(Z)
        for wi, x in zip(w, C, strict=True):
            Cm = np.ascontiguousarray(local_cost_matrix(Z, x))
            R = _dp.soft_dtw_forward(Cm, float(gamma))
            E = _dp.soft_dtw_backward(Cm, R, float(gamma))
            val += wi * R[Cm.shape[0], Cm.shape[1]]
            # d C_ij / d Z_i = 2 (Z_i - x_j)
            grad += wi * 2 * (E.sum(1)[:, None] * Z - E @ x)
        return val, grad.ravel()

    res = minimize(fg, Z0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    return res.x.reshape(shape)


_ = window_mask  # re-exported helpers used by examples

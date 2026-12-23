"""Matrix profile and k-nearest-neighbour profiles of subsequences.

For every subsequence of width ``w`` the z-normalized Euclidean distance
to all other subsequences is computed with the STOMP recurrence of the
sliding dot products (Zhu et al., 2016); trivial matches closer than an
exclusion zone are ignored. The matrix profile (Yeh et al., 2016) keeps the
nearest neighbour; the kNN profile keeps the ``k`` nearest, as needed by the
classification score profile (ClaSP, Ermshaus et al., 2023). Multivariate
series use the sum of the squared z-normalized distances of the channels.
"""

from __future__ import annotations

import numpy as np

from .._base import as_series

__all__ = ["sliding_mean_std", "zdist_row", "knn_profile", "matrix_profile", "auto_window"]


def sliding_mean_std(x: np.ndarray, w: int):
    c1 = np.r_[0.0, np.cumsum(x)]
    c2 = np.r_[0.0, np.cumsum(x * x)]
    mu = (c1[w:] - c1[:-w]) / w
    var = (c2[w:] - c2[:-w]) / w - mu**2
    # floor for flat windows, relative to the variance of the series: no dependence on its unit
    return mu, np.sqrt(np.maximum(var, 1e-12 * (float(np.var(x)) or 1.0)))


def zdist_row(qt, w, mu_i, sd_i, mu, sd):
    """z-normalized squared distances of one subsequence to all others from
    their sliding dot products ``qt``."""
    corr = (qt - w * mu_i * mu) / (w * sd_i * sd)
    return np.maximum(2 * w * (1 - np.clip(corr, -1.0, 1.0)), 0.0)


def knn_profile(X, w: int, k: int = 3, exclusion: float = 0.5, normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Indices and distances of the ``k`` nearest subsequences of every
    subsequence of width ``w``.

    Returns ``(idx, dist)``, both ``(N, k)`` with ``N = T - w + 1``; the
    exclusion zone around the query is ``exclusion * w`` samples. With
    ``normalize=False`` the plain Euclidean distance is used, which keeps
    level and amplitude differences visible.
    """
    A = as_series(X)
    T, n = A.shape
    N = T - w + 1
    if N <= 2 * k + 1:
        raise ValueError("series too short for this window and k")
    excl = max(1, int(np.ceil(exclusion * w)))
    stats_ = [sliding_mean_std(A[:, c], w) for c in range(n)]
    sq_ = [np.convolve(A[:, c] ** 2, np.ones(w), mode="valid") for c in range(n)]
    # first row dot products for every channel
    qts = [np.convolve(A[:, c], A[:w, c][::-1], mode="valid") for c in range(n)]
    first_col = [np.convolve(A[:, c], A[:w, c][::-1], mode="valid") for c in range(n)]
    idx = np.empty((N, k), dtype=int)
    dist = np.empty((N, k))
    for i in range(N):
        if i > 0:
            for c in range(n):
                x = A[:, c]
                q = qts[c]
                q[1:] = q[:-1] - x[i - 1] * x[: N - 1] + x[i + w - 1] * x[w: w + N - 1]
                q[0] = first_col[c][i]
        d = np.zeros(N)
        for c in range(n):
            if normalize:
                mu, sd = stats_[c]
                d += zdist_row(qts[c], w, mu[i], sd[i], mu, sd)
            else:
                ss = sq_[c]
                d += np.maximum(ss[i] + ss - 2 * qts[c], 0.0)
        lo, hi = max(0, i - excl), min(N, i + excl + 1)
        d[lo:hi] = np.inf
        part = np.argpartition(d, k)[:k]
        order = part[np.argsort(d[part])]
        idx[i], dist[i] = order, np.sqrt(d[order])
    return idx, dist


def matrix_profile(X, w: int, exclusion: float = 0.5, normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Matrix profile (nearest-neighbour distance) and its index."""
    idx, dist = knn_profile(X, w, k=1, exclusion=exclusion, normalize=normalize)
    return dist[:, 0], idx[:, 0]


def auto_window(X, lo: int = 10, hi: int | None = None) -> int:
    """Subsequence width from the first dominant autocorrelation peak of every
    channel (median over channels), bounded to ``[lo, hi]`` (default
    ``hi = T/10``). A simple stand-in for the SuSS heuristic of Ermshaus et al."""
    A = as_series(X)
    T = A.shape[0]
    hi = max(lo + 1, T // 10) if hi is None else hi
    ws = []
    for c in range(A.shape[1]):
        x = A[:, c] - A[:, c].mean()
        if np.allclose(x, 0):
            continue
        f = np.fft.rfft(x, n=2 * T)
        ac = np.fft.irfft(f * np.conj(f))[:T]
        ac = ac / ac[0]
        peaks = [t for t in range(lo, min(hi, T - 1)) if ac[t] > ac[t - 1] and ac[t] >= ac[t + 1] and ac[t] > 0.1]
        if peaks:
            ws.append(peaks[0])
    if not ws:
        return int(np.clip(T // 50, lo, hi))
    return int(np.clip(np.median(ws), lo, hi))

"""Image and spectral representations.

* :func:`recurrence_plot` -- thresholded or unthresholded distance matrix of
  the (delay-embedded) states (Eckmann, Kamphorst and Ruelle, 1987);
* :func:`gramian_angular_field` -- summation/difference angular fields
  (Wang and Oates, 2015);
* :func:`markov_transition_field` -- quantile-state transition
  probabilities arranged in time (Wang and Oates, 2015);
* :func:`dft_coefficients`, :func:`haar_dwt`, :func:`chebyshev_coefficients`
  -- classical dimensionality-reducing transforms.
"""

from __future__ import annotations

import numpy as np

from .._base import as_series

__all__ = ["recurrence_plot", "gramian_angular_field", "markov_transition_field", "dft_coefficients", "haar_dwt",
           "chebyshev_coefficients"]


def recurrence_plot(X, epsilon: float | None = None, dim: int = 1, tau: int = 1, percentage: float | None = None):
    """Recurrence plot. Without ``epsilon``/``percentage`` the distance matrix
    is returned (unthresholded RP); ``percentage`` (0--100) sets ε so that
    that percentage of the pairs recur (the recurrence rate)."""
    from scipy.spatial.distance import pdist, squareform

    from ..preprocessing import delay_embedding

    A = as_series(X)
    S = delay_embedding(A[:, 0], dim, tau) if (dim > 1 and A.shape[1] == 1) else A
    D = squareform(pdist(S))
    if percentage is not None:
        epsilon = float(np.percentile(D, percentage))
    if epsilon is None:
        return D
    return (D <= epsilon).astype(int)


def gramian_angular_field(x, kind: str = "summation", n_bins: int | None = None):
    """Gramian angular field of a univariate series rescaled to [-1, 1]
    (optionally PAA-reduced to ``n_bins`` samples)."""
    from .piecewise import paa

    v = as_series(x)[:, 0]
    if n_bins:
        v = paa(v, n_bins)[:, 0]
    lo, hi = v.min(), v.max()
    s = 2 * (v - lo) / (hi - lo) - 1 if hi > lo else np.zeros_like(v)
    phi = np.arccos(np.clip(s, -1, 1))
    if kind == "summation":
        return np.cos(phi[:, None] + phi[None, :])
    if kind == "difference":
        return np.sin(phi[:, None] - phi[None, :])
    raise ValueError("kind must be 'summation' or 'difference'")


def markov_transition_field(x, n_states: int = 8, n_bins: int | None = None):
    """Markov transition field: entry ``(i, j)`` is the probability of moving
    from the quantile state of sample ``i`` to that of sample ``j``."""
    from .piecewise import paa

    v = as_series(x)[:, 0]
    q = np.quantile(v, np.linspace(0, 1, n_states + 1)[1:-1])
    s = np.searchsorted(q, v)
    W = np.zeros((n_states, n_states))
    np.add.at(W, (s[:-1], s[1:]), 1)
    W = W / np.maximum(W.sum(1, keepdims=True), 1)
    M = W[s][:, s]
    if n_bins:
        idx = np.array_split(np.arange(len(v)), n_bins)
        M = np.array([[M[np.ix_(a, b)].mean() for b in idx] for a in idx])
        _ = paa
    return M


def dft_coefficients(X, n_coefficients: int = 8) -> np.ndarray:
    """Magnitudes of the first DFT coefficients of every variable (rows)."""
    A = as_series(X)
    F = np.abs(np.fft.rfft(A, axis=0)) / A.shape[0]
    return F[:n_coefficients].T


def haar_dwt(X, level: int | None = None) -> list[np.ndarray]:
    """Haar wavelet decomposition (approximation, details per level) of every
    variable; series are zero-padded to a power of two."""
    A = as_series(X)
    T = 1 << (A.shape[0] - 1).bit_length()
    cur = np.vstack([A, np.zeros((T - A.shape[0], A.shape[1]))])
    level = int(np.log2(T)) if level is None else level
    details = []
    for _ in range(level):
        a = (cur[0::2] + cur[1::2]) / np.sqrt(2)
        d = (cur[0::2] - cur[1::2]) / np.sqrt(2)
        details.append(d)
        cur = a
        if len(cur) == 1:
            break
    return [cur, *details[::-1]]


def chebyshev_coefficients(X, degree: int = 8) -> np.ndarray:
    """Chebyshev polynomial coefficients of every variable (Cai and Ng, 2004)."""
    A = as_series(X)
    t = np.linspace(-1, 1, A.shape[0])
    return np.array([np.polynomial.chebyshev.chebfit(t, A[:, j], degree) for j in range(A.shape[1])])

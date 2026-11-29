"""Symbolic representations.

* :class:`SAX` -- symbolic aggregate approximation (Lin, Keogh, Lonardi and
  Chiu, 2003; Lin et al., 2007): z-normalization, PAA and equiprobable
  Gaussian breakpoints, with the lower-bounding MINDIST;
* :func:`abba` -- adaptive Brownian bridge-based aggregation (Elsworth and
  Güttel, 2020): tolerance-driven linear compression into (length,
  increment) pieces and their k-means digitization into symbols;
* :func:`sfa` -- symbolic Fourier approximation (Schäfer and Högqvist,
  2012): low-frequency DFT coefficients binned by multiple coefficient
  binning.
Symbol sequences can be mined further, for example with the sequential
pattern mining and visualization of the companion package ``spmviz``
(:func:`mvtsa.io.to_spmviz`).
"""

from __future__ import annotations

import string

import numpy as np
from scipy import stats

from .._base import as_series
from .piecewise import paa

__all__ = ["SAX", "sax", "abba", "sfa"]


class SAX:
    """SAX transform with ``n_segments`` PAA frames and ``alphabet_size`` symbols.

    Examples
    --------
    >>> s = SAX(4, 3)
    >>> s.transform(np.arange(16.0))
    ['a', 'a', 'c', 'c']
    """

    def __init__(self, n_segments: int = 8, alphabet_size: int = 4):
        self.n_segments = n_segments
        self.alphabet_size = alphabet_size
        self.breakpoints_ = stats.norm.ppf(np.linspace(0, 1, alphabet_size + 1)[1:-1])
        self.alphabet_ = list(string.ascii_lowercase[:alphabet_size])

    def to_indices(self, x) -> np.ndarray:
        A = as_series(x)
        Z = (A - A.mean(0)) / np.where(A.std(0) < 1e-12, 1.0, A.std(0))
        P = paa(Z, self.n_segments)
        return np.searchsorted(self.breakpoints_, P)

    def transform(self, x):
        """Symbol list (univariate) or list of words per variable."""
        I = self.to_indices(x)
        if I.shape[1] == 1:
            return [self.alphabet_[i] for i in I[:, 0]]
        return ["".join(self.alphabet_[i] for i in I[:, j]) for j in range(I.shape[1])]

    def mindist(self, a, b, length: int) -> float:
        """Lower bound of the Euclidean distance of the z-normalized series
        from their SAX index arrays (Lin et al., 2003)."""
        bp = self.breakpoints_
        A, B = np.asarray(a).ravel(), np.asarray(b).ravel()
        hi, lo = np.maximum(A, B), np.minimum(A, B)
        cell = np.where(hi - lo <= 1, 0.0, bp[np.maximum(hi - 1, 0)] - bp[np.minimum(lo, len(bp) - 1)])
        return float(np.sqrt(length / len(A)) * np.sqrt(np.sum(cell**2)))


def sax(x, n_segments: int = 8, alphabet_size: int = 4):
    """Shorthand for ``SAX(n_segments, alphabet_size).transform(x)``."""
    return SAX(n_segments, alphabet_size).transform(x)


def abba(x, tol: float = 0.1, n_symbols: int | None = None, scale: float = 1.0, random_state=0):
    """ABBA symbolic representation of a univariate series.

    Parameters
    ----------
    tol : float
        Compression tolerance: a linear piece is extended while the squared
        error stays below :math:`(\\ell-1)\\,\\text{tol}^2`.
    n_symbols : int, optional
        Number of symbols (k-means clusters of the pieces); default: the
        smallest k for which the clustering error is below the tolerance
        bound, at most 26.
    scale : float
        Weight of the length relative to the increment in the clustering.

    Returns
    -------
    symbols : str
    pieces : array (m, 2)
        (length, increment) of every piece.
    centers : array (k, 2)
        Representative (length, increment) of every symbol.
    """
    from sklearn.cluster import KMeans

    v = as_series(x)[:, 0]
    v = (v - v.mean()) / (v.std() or 1.0)
    pieces = []
    i = 0
    T = len(v)
    while i < T - 1:
        j = i + 1
        while j + 1 < T:
            seg = v[i:j + 2]
            line = v[i] + (v[j + 1] - v[i]) * np.arange(len(seg)) / (len(seg) - 1)
            if np.sum((seg - line) ** 2) > (len(seg) - 2) * tol**2:
                break
            j += 1
        pieces.append((j - i, v[j] - v[i]))
        i = j
    P = np.array(pieces, float)
    sl = P[:, 0].std() or 1.0
    si = P[:, 1].std() or 1.0
    Z = np.column_stack([scale * P[:, 0] / sl, P[:, 1] / si])
    if n_symbols is None:
        n_symbols = 1
        for k in range(1, min(26, len(P)) + 1):
            km = KMeans(k, n_init=5, random_state=random_state).fit(Z)
            if km.inertia_ / len(P) <= tol**2:
                n_symbols = k
                break
            n_symbols = k
    km = KMeans(min(n_symbols, len(P)), n_init=5, random_state=random_state).fit(Z)
    order = np.argsort(km.cluster_centers_[:, 1])  # symbols ordered by increment
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    letters = string.ascii_lowercase + string.ascii_uppercase
    symbols = "".join(letters[rank[c]] for c in km.labels_)
    centers = km.cluster_centers_[order] / np.array([scale / sl, 1 / si])
    return symbols, P, centers


def sfa(x, n_coefficients: int = 4, alphabet_size: int = 4, breakpoints=None):
    """SFA word of a univariate series: the first ``n_coefficients``
    real/imaginary DFT values discretized by per-coefficient breakpoints
    (equi-depth bins learned from the given ``breakpoints`` or Gaussian
    quantiles scaled by the coefficient magnitude)."""
    v = as_series(x)[:, 0]
    v = (v - v.mean()) / (v.std() or 1.0)
    F = np.fft.rfft(v) / len(v)
    coefs = []
    for c in F[1: n_coefficients // 2 + 2]:
        coefs.extend([c.real, c.imag])
    coefs = np.array(coefs[:n_coefficients])
    if breakpoints is None:
        q = stats.norm.ppf(np.linspace(0, 1, alphabet_size + 1)[1:-1]) / np.sqrt(len(v))
        breakpoints = np.tile(q, (n_coefficients, 1))
    letters = string.ascii_lowercase
    return "".join(letters[int(np.searchsorted(breakpoints[k], coefs[k]))] for k in range(len(coefs)))

"""Edit distances, soft-DTW, alignment kernels and shift-invariant distances.

* :func:`lcss` -- longest common subsequence similarity turned into a
  distance (Vlachos, Kollios and Gunopulos, 2002);
* :func:`edr` -- edit distance on real sequences (Chen, Özsu and Oria, 2005);
* :func:`erp` -- edit distance with real penalty (Chen and Ng, 2004), a metric;
* :func:`twed` -- time warp edit distance (Marteau, 2009), a metric that uses
  the time stamps;
* :func:`msm` -- move--split--merge (Stefan, Athitsos and Das, 2013), a metric;
* :func:`soft_dtw` and :func:`soft_dtw_alignment` -- the differentiable
  soft-minimum relaxation of DTW and its expected alignment matrix (Cuturi
  and Blondel, 2017); :func:`soft_dtw_divergence` -- its debiased,
  non-negative version (Blondel, Mensch and Vert, 2021);
* :func:`gak` -- the global alignment kernel (Cuturi et al., 2007; Cuturi,
  2011), a positive definite kernel over all alignments;
* :func:`ncc`, :func:`sbd` -- normalized cross-correlation and the
  shape-based distance of k-Shape (Paparrizos and Gravano, 2015).
"""

from __future__ import annotations

import numpy as np

from .._base import as_series
from . import _dp
from .dtw import local_cost_matrix

__all__ = ["lcss", "edr", "erp", "twed", "msm", "soft_dtw", "soft_dtw_alignment", "soft_dtw_divergence",
           "gak", "ncc", "sbd"]


def _eps_default(X, Y):
    return 0.25 * float(np.mean(np.r_[X.std(0), Y.std(0)]) or 1.0)


def lcss(x, y, epsilon: float | None = None, delta: int | float | None = None) -> float:
    """LCSS distance :math:`1-LCSS/\\min(T_x,T_y)`.

    Two samples match if every coordinate differs by at most ``epsilon``
    (default: a quarter of the mean standard deviation) and their indices by
    at most ``delta`` (an int, a fraction of the length, or ``None``)."""
    X, Y = as_series(x), as_series(y)
    eps = _eps_default(X, Y) if epsilon is None else float(epsilon)
    if delta is None:
        dl = -1
    else:
        dl = int(delta * max(len(X), len(Y))) if 0 < delta < 1 else int(delta)
    L = _dp.lcss_kernel(X, Y, eps, dl)
    return float(1.0 - L / min(len(X), len(Y)))


def edr(x, y, epsilon: float | None = None, normalize: bool = True) -> float:
    """Edit distance on real sequences; with ``normalize`` divided by the
    longer length."""
    X, Y = as_series(x), as_series(y)
    eps = _eps_default(X, Y) if epsilon is None else float(epsilon)
    d = _dp.edr_kernel(X, Y, eps)
    return float(d / max(len(X), len(Y)) if normalize else d)


def erp(x, y, g=0.0) -> float:
    """Edit distance with real penalty; gaps cost the distance to the
    reference value ``g`` (scalar or vector)."""
    X, Y = as_series(x), as_series(y)
    gv = np.full(X.shape[1], float(g)) if np.isscalar(g) else np.asarray(g, float)
    return float(_dp.erp_kernel(X, Y, gv))


def twed(x, y, nu: float = 0.001, lam: float = 1.0, tx=None, ty=None) -> float:
    """Time warp edit distance with stiffness ``nu`` and edit penalty ``lam``;
    ``tx``, ``ty`` are time stamps (default: sample indices)."""
    X, Y = as_series(x), as_series(y)
    tx = np.arange(1, len(X) + 1, dtype=float) if tx is None else np.asarray(tx, float)
    ty = np.arange(1, len(Y) + 1, dtype=float) if ty is None else np.asarray(ty, float)
    return float(_dp.twed_kernel(X, tx, Y, ty, float(nu), float(lam)))


def msm(x, y, c: float = 1.0) -> float:
    """Move--split--merge distance with split/merge cost ``c``; multivariate
    series are compared channel by channel (sum, the independent strategy of
    Shifaz et al., 2023)."""
    X, Y = as_series(x), as_series(y)
    return float(sum(_dp.msm_kernel(np.ascontiguousarray(X[:, k]), np.ascontiguousarray(Y[:, k]), float(c))
                     for k in range(X.shape[1])))


def soft_dtw(x, y, gamma: float = 1.0, metric="sqeuclidean") -> float:
    """Soft-DTW value :math:`\\mathrm{dtw}_\\gamma=-\\gamma\\log\\sum_A
    e^{-\\langle A,C\\rangle/\\gamma}`; tends to DTW as :math:`\\gamma\\to0`."""
    C = np.asarray(x, float) if metric == "precomputed" else local_cost_matrix(x, y, metric)
    R = _dp.soft_dtw_forward(np.ascontiguousarray(C), float(gamma))
    return float(R[C.shape[0], C.shape[1]])


def soft_dtw_alignment(x, y, gamma: float = 1.0, metric="sqeuclidean"):
    """Soft-DTW value and the expected alignment matrix
    :math:`E=\\nabla_C\\,\\mathrm{dtw}_\\gamma(C)`: a fuzzy warping path whose
    entries are the probabilities that two samples are aligned under the
    Gibbs distribution over all alignments. It visualizes the uncertainty of
    an alignment (:func:`mvtsa.viz.plot_alignment_uncertainty`)."""
    C = local_cost_matrix(x, y, metric) if metric != "precomputed" else np.asarray(x, float)
    C = np.ascontiguousarray(C)
    R = _dp.soft_dtw_forward(C, float(gamma))
    E = _dp.soft_dtw_backward(C, R, float(gamma))
    return float(R[C.shape[0], C.shape[1]]), E


def soft_dtw_divergence(x, y, gamma: float = 1.0) -> float:
    """Soft-DTW divergence :math:`\\mathrm{dtw}_\\gamma(x,y)-\\tfrac12
    (\\mathrm{dtw}_\\gamma(x,x)+\\mathrm{dtw}_\\gamma(y,y))\\ge0`, zero iff
    :math:`x=y` (Blondel et al., 2021)."""
    return float(soft_dtw(x, y, gamma) - 0.5 * (soft_dtw(x, x, gamma) + soft_dtw(y, y, gamma)))


def gak(x, y, sigma: float | None = None, triangular: int = 0, normalize: bool = True, log: bool = False) -> float:
    """Global alignment kernel with a Gaussian local kernel.

    ``sigma`` defaults to the bandwidth heuristic of Cuturi (2011),
    :math:`\\sigma=\\text{median distance}\\sqrt{\\text{median length}}`;
    ``triangular > 0`` restricts the alignments to a band (triangular
    kernel weights). With ``normalize`` the kernel is divided by the
    geometric mean of the self-similarities (values in (0, 1]).
    """
    X, Y = as_series(x), as_series(y)
    D2 = local_cost_matrix(X, Y, "sqeuclidean")
    if sigma is None:
        med = np.median(np.sqrt(D2)) or 1.0
        sigma = float(med * np.sqrt(np.median([len(X), len(Y)])))

    def logk(D):
        K = -D / (2 * sigma**2)
        K = K - np.log(2.0 - np.exp(K))  # the positive definite local kernel of Cuturi (2011)
        if triangular:
            n, m = D.shape
            T = triangular
            w = 1 - np.abs(np.arange(n)[:, None] - np.arange(m)[None, :]) / T
            with np.errstate(divide="ignore"):
                K = np.where(w > 0, K + np.log(np.clip(w, 1e-300, None)), -np.inf)
        return np.ascontiguousarray(K)

    v = _dp.gak_kernel(logk(D2))
    if normalize:
        vx = _dp.gak_kernel(logk(local_cost_matrix(X, X)))
        vy = _dp.gak_kernel(logk(local_cost_matrix(Y, Y)))
        v = v - 0.5 * (vx + vy)
    return float(v if log else np.exp(v))


def ncc(x, y) -> np.ndarray:
    """Coefficient-normalized cross-correlation sequence of two series
    (summed over the channels), computed with the FFT; length ``T_x+T_y-1``."""
    X, Y = as_series(x), as_series(y)
    L = len(X) + len(Y) - 1
    nfft = 1 << (L - 1).bit_length()
    cc = np.zeros(L)
    for k in range(X.shape[1]):
        fx = np.fft.rfft(X[:, k], nfft)
        fy = np.fft.rfft(Y[:, k], nfft)
        r = np.fft.irfft(fx * np.conj(fy), nfft)
        cc += np.r_[r[-(len(Y) - 1):], r[: len(X)]] if len(Y) > 1 else r[: len(X)]
    den = np.linalg.norm(X) * np.linalg.norm(Y)
    return cc / den if den > 0 else cc


def sbd(x, y, return_shift: bool = False):
    """Shape-based distance :math:`1-\\max_w NCC_w(x,y)` of k-Shape (in [0, 2]);
    with ``return_shift`` also the optimal shift of ``y``."""
    c = ncc(x, y)
    k = int(np.argmax(c))
    d = float(1.0 - c[k])
    if return_shift:
        return d, k - (len(as_series(y)) - 1)
    return d

"""Goal-oriented segmentation by Fisher information.

When the purpose of the analysis is the identification of a process model,
the useful parts of historical data are those that carry information on the
model parameters. The Fisher information matrix (FIM) of a segment,

.. math:: F(a,b)=\\frac1{b-a}\\sum_{t=a}^{b-1}S(t)^{\\mathsf T}Q\\,S(t),

where :math:`S(t)=\\partial y(t)/\\partial p` holds the output sensitivities
with respect to the parameters, quantifies this information
(optimal experiment design, OED). Two segmentation principles of Dobos,
Bankó and Abonyi (2009, 2010) and Dobos and Abonyi (2011, 2013) are
implemented:

* ``method="criterion"`` -- an OED criterion (D, E, A or the smallest
  eigenvalue) is computed in a moving window, producing an "evaluating time
  series" that is segmented by a classical univariate method (PAA, PLA or
  bottom-up L2); segments are then ranked by their information content;
* ``method="eigen"`` -- the *direction* of the information is compared:
  neighbouring segments are merged in the order of the Krzanowski similarity
  of the eigenvectors of their FIMs (bottom-up), so that the segments carry
  information on different parameter sets.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .._base import BaseSegmenter, Segmentation
from ..representation.pca_models import krzanowski_similarity
from .neighbors import NeighborMergeSegmenter
from .search import BottomUp

__all__ = [
    "fisher_information",
    "oed_criteria",
    "criterion_series",
    "finite_difference_sensitivities",
    "arx_sensitivities",
    "FisherSegmenter",
]


def _as_sens(S):
    S = np.asarray(S, float)
    if S.ndim == 2:
        S = S[:, None, :]
    if S.ndim != 3:
        raise ValueError("sensitivities must be (T, p) or (T, n_outputs, p)")
    return S


def fisher_information(S, a: int = 0, b: int | None = None, Q=None, normalize: bool = True) -> np.ndarray:
    """Fisher information matrix of the samples ``[a, b)`` from the
    sensitivities ``S`` ``(T, p)`` or ``(T, n_outputs, p)``; ``Q`` is the
    inverse measurement-error covariance of the outputs."""
    S = _as_sens(S)
    b = len(S) if b is None else b
    blk = S[a:b]
    if Q is None:
        F = np.einsum("tko,tkp->op", blk, blk)
    else:
        F = np.einsum("tko,kl,tlp->op", blk, np.atleast_2d(Q), blk)
    return F / max(b - a, 1) if normalize else F


def oed_criteria(F, ridge: float = 1e-12) -> dict[str, float]:
    """OED criteria of a Fisher information matrix.

    Returns ``logD`` (log-determinant; larger = more informative), ``E``
    (condition number :math:`\\lambda_{max}/\\lambda_{min}`, the modified
    E-criterion of Bernaerts et al. (2002) used by Dobos et al.; smaller =
    better), ``Emin`` (smallest eigenvalue; larger = better) and ``A``
    (trace of the inverse, the mean parameter variance; smaller = better).
    """
    F = np.atleast_2d(F)
    lam = np.clip(np.linalg.eigvalsh((F + F.T) / 2), 0.0, None)
    scale = max(lam.max(), 1e-300)
    lam_r = lam + ridge * scale
    return {
        "logD": float(np.sum(np.log(lam_r))),
        "E": float(lam_r.max() / lam_r.min()),
        "Emin": float(lam.min()),
        "A": float(np.sum(1.0 / lam_r)),
    }


def criterion_series(S, window: int, criterion: str = "E", Q=None, center: bool = True) -> np.ndarray:
    """Moving-window OED criterion: the "evaluating time series" of Dobos,
    Bankó and Abonyi (2010). Value ``t`` describes the window centered on
    ``t`` (or ending at ``t`` if ``center=False``); edges reuse the nearest
    complete window."""
    S = _as_sens(S)
    T = len(S)
    w = int(window)
    if w < 2 or w > T:
        raise ValueError("window must be between 2 and the length of the series")
    if Q is None:
        outer = np.einsum("tko,tkp->top", S, S)
    else:
        outer = np.einsum("tko,kl,tlp->top", S, np.atleast_2d(Q), S)
    cum = np.zeros((T + 1, *outer.shape[1:]))
    np.cumsum(outer, axis=0, out=cum[1:])
    vals = np.empty(T - w + 1)
    for k in range(T - w + 1):
        vals[k] = oed_criteria((cum[k + w] - cum[k]) / w)[criterion]
    out = np.empty(T)
    off = w // 2 if center else w - 1
    out[off:off + len(vals)] = vals
    out[:off] = vals[0]
    out[off + len(vals):] = vals[-1]
    return out


def finite_difference_sensitivities(simulate: Callable, params, rel_step: float = 1e-3, relative: bool = True):
    """Output sensitivities :math:`\\partial y/\\partial p` by forward finite
    differences.

    Parameters
    ----------
    simulate : callable
        ``simulate(params) -> array (T, n_outputs)``: the model output for a
        parameter vector (with the measured input profile fixed inside).
    params : array (p,)
        Nominal parameters :math:`p_0`.
    relative : bool
        Return :math:`p_i\\,\\partial y/\\partial p_i` (scaled sensitivities),
        which makes parameters of different magnitude comparable.

    Returns
    -------
    S : array (T, n_outputs, p)
    """
    p0 = np.asarray(params, float)
    y0 = np.asarray(simulate(p0), float)
    if y0.ndim == 1:
        y0 = y0[:, None]
    S = np.empty((*y0.shape, len(p0)))
    for i in range(len(p0)):
        h = rel_step * (abs(p0[i]) if p0[i] != 0 else 1.0)
        p = p0.copy()
        p[i] += h
        yi = np.asarray(simulate(p), float).reshape(y0.shape)
        d = (yi - y0) / h
        S[..., i] = d * p0[i] if relative else d
    return S


def arx_sensitivities(u, y, na: int = 1, nb: int = 1, delay: int = 1) -> np.ndarray:
    """Sensitivities of the one-step-ahead prediction of an ARX model,
    :math:`\\hat y(k)=\\sum_i a_i y(k-i)+\\sum_j b_j u(k-d-j+1)`, with respect to
    its parameters: the regressor vector itself. Rows before the first full
    regressor are zero. Returns ``(T, na + nb)``."""
    u = np.asarray(u, float).ravel()
    y = np.asarray(y, float).ravel()
    T = len(y)
    S = np.zeros((T, na + nb))
    for k in range(T):
        row = []
        ok = True
        for i in range(1, na + 1):
            if k - i < 0:
                ok = False
                break
            row.append(y[k - i])
        for j in range(nb):
            idx = k - delay - j
            if idx < 0:
                ok = False
                break
            row.append(u[idx])
        if ok:
            S[k] = row
    return S


class FisherSegmenter(BaseSegmenter):
    """Segmentation of historical data by the information they carry on the
    parameters of a process model.

    ``fit`` takes the *sensitivities* ``S`` ``(T, p)`` or
    ``(T, n_outputs, p)`` (computed from the model along the measured
    inputs, e.g. by :func:`finite_difference_sensitivities` or
    :func:`arx_sensitivities`), not the raw measurements.

    Parameters
    ----------
    method : {"criterion", "eigen"}
        See the module documentation.
    n_segments : int, optional
    criterion : {"E", "logD", "A", "Emin"}
        OED criterion of the ``"criterion"`` method.
    window : int
        Moving window of the criterion series.
    segmentation : {"bottomup", "paa"}
        How the criterion series is segmented: bottom-up with the L2 cost, or
        PAA (equal-length frames) as in Dobos et al. (2009).
    n_eigenvectors : int
        Number of leading FIM eigenvectors compared by the ``"eigen"`` method.
    initial_size : int
        Initial segment length of the bottom-up searches.
    Q : array, optional
        Output weighting (inverse measurement-error covariance).
    log_criterion : bool
        Segment the logarithm of a positive criterion (E, A, Emin).

    Attributes
    ----------
    criterion_ : array (T,)
        Evaluating time series (``"criterion"`` method).
    ranking_ : pandas.DataFrame
        OED criteria of every segment, most informative first (by logD).

    Examples
    --------
    >>> rng = np.random.default_rng(1)
    >>> u = np.r_[np.zeros(100), rng.normal(size=100), np.zeros(100)]
    >>> S = np.column_stack([u, 0.1 * np.ones(300)])     # sensitivities
    >>> seg = FisherSegmenter(n_segments=3, window=20).segment(S)
    >>> seg.n_segments
    3
    """

    def __init__(self, method: str = "criterion", n_segments: int | None = 3, criterion: str = "E", window: int = 30,
                 segmentation: str = "bottomup", n_eigenvectors: int = 1, initial_size: int = 10, Q=None,
                 log_criterion: bool = True, threshold: float | None = None):
        self.method = method
        self.n_segments = n_segments
        self.criterion = criterion
        self.window = window
        self.segmentation = segmentation
        self.n_eigenvectors = n_eigenvectors
        self.initial_size = initial_size
        self.Q = Q
        self.log_criterion = log_criterion
        self.threshold = threshold

    def fit(self, X, y=None):
        S = _as_sens(X)
        self.sensitivities_ = S
        seg = self._segment_sens(S)
        seg.meta.setdefault("method", "FisherSegmenter")
        self.segmentation_ = seg
        self.change_points_ = seg.change_points
        self.n_samples_ = len(S)
        self.ranking_ = self.rank_segments(seg)
        return self

    def _segment_sens(self, S):
        T = len(S)
        if self.method == "criterion":
            c = criterion_series(S, self.window, self.criterion, self.Q)
            if self.log_criterion and self.criterion != "logD":
                c = np.log(np.maximum(c, 1e-300))
            self.criterion_ = c
            if self.segmentation == "paa":
                k = int(self.n_segments or 3)
                cps = np.linspace(0, T, k + 1).round().astype(int)[1:-1]
                return Segmentation(cps, T, meta={"method": "FisherSegmenter", "criterion": self.criterion})
            seg = BottomUp("l2", n_segments=self.n_segments, penalty=self.threshold,
                           initial_size=self.initial_size).segment(c)
            seg.meta.update({"method": "FisherSegmenter", "criterion": self.criterion})
            return seg
        if self.method == "eigen":
            k = int(self.n_eigenvectors)
            Q = self.Q

            def diss(_, left, right):
                Fa = fisher_information(S, *left, Q=Q)
                Fb = fisher_information(S, *right, Q=Q)
                _, Ua = np.linalg.eigh(Fa)
                _, Ub = np.linalg.eigh(Fb)
                return 1.0 - krzanowski_similarity(Ua[:, ::-1][:, :k], Ub[:, ::-1][:, :k])

            nm = NeighborMergeSegmenter(diss, n_segments=self.n_segments, threshold=self.threshold,
                                        initial_size=max(self.initial_size, S.shape[2] + 1), name="FisherSegmenter")
            seg = nm.segment(np.zeros((T, 1)))
            self.tree_ = nm.tree_
            return seg
        raise ValueError(f"unknown method {self.method!r}")

    def rank_segments(self, segmentation=None):
        """OED criteria of every segment, most informative (largest logD) first."""
        import pandas as pd

        seg = self.segmentation_ if segmentation is None else segmentation
        rows = []
        for i, (a, b) in enumerate(seg.segments):
            crit = oed_criteria(fisher_information(self.sensitivities_, a, b, self.Q))
            rows.append({"segment": i, "start": a, "stop": b, **crit})
        df = pd.DataFrame(rows)
        return df.sort_values("logD", ascending=False).reset_index(drop=True)

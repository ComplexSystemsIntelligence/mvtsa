"""Fuzzy segmentation by modified Gath--Geva clustering.

Segmentation is a constrained clustering problem: samples are grouped by
similarity, but a group must consist of successive time points. Abonyi,
Feil, Németh and Árva (2003, 2005) solved it with a modified Gath--Geva
clustering of the extended data :math:`z_k=[t_k,\\,x_k^{\\mathsf T}]`: every
cluster :math:`i` is the product of a Gaussian in time, which keeps the
cluster contiguous and gives a fuzzy set of the segment along the time
axis, and a probabilistic PCA model of the variables, which measures the
homogeneity of the segment by its hidden (latent) structure:

.. math::
    p(z_k\\mid\\eta_i)=\\mathcal N(t_k\\mid v_i^t,\\sigma_i^2)\\;
    \\mathcal N(x_k\\mid v_i^x,\\,W_iW_i^{\\mathsf T}+\\sigma_{x,i}^2I).

The distance of a sample from a cluster is the inverse of the weighted
density, :math:`D_{ik}^2=1/(\\alpha_i\\,p(z_k\\mid\\eta_i))`, and the fuzzy
memberships follow the Gath--Geva (fuzzy maximum likelihood) iteration.
The number of segments is chosen by compatible cluster merging: adjacent
clusters whose PPCA subspaces are similar and whose time fuzzy sets overlap
are merged.

With ``lags > 0`` the PPCA models are fitted to the lag-extended samples,
which combines the fuzzy segmentation with dynamic PCA (an extension
introduced in mvtsa).
"""

from __future__ import annotations

import numpy as np

from .._base import BaseSegmenter, Segmentation
from ..preprocessing import dynamize
from ..representation.pca_models import PPCAModel, krzanowski_similarity

__all__ = ["GGSegmenter"]


def _logsumexp(L, axis=0):
    m = L.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(L - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def monotone_labels(U: np.ndarray, min_length: int = 1) -> np.ndarray:
    """Contiguous crisp segmentation that agrees best with fuzzy memberships.

    The clusters (columns of ``U``, ordered in time) are visited in order,
    each at most once; dynamic programming maximizes
    :math:`\\sum_t\\log u_{t,\\ell(t)}` over non-decreasing label sequences
    :math:`\\ell(t)`. Unlike the per-sample maximum, the result never splits a
    segment into alternating fragments.
    """
    T, c = U.shape
    L = np.log(np.clip(U, 1e-300, None))
    D = np.full((T, c), -np.inf)
    P = np.zeros((T, c), dtype=int)
    D[0] = L[0]
    for t in range(1, T):
        best_prev = np.maximum.accumulate(D[t - 1])
        arg_prev = np.zeros(c, dtype=int)
        cur = 0
        for j in range(c):
            if D[t - 1, j] >= D[t - 1, cur]:
                cur = j
            arg_prev[j] = cur
        D[t] = best_prev + L[t]
        P[t] = arg_prev
    lab = np.empty(T, dtype=int)
    lab[-1] = int(np.argmax(D[-1]))
    for t in range(T - 1, 0, -1):
        lab[t - 1] = P[t, lab[t]]
    return lab


class GGSegmenter(BaseSegmenter):
    """Fuzzy segmentation with time-constrained PPCA clusters.

    Parameters
    ----------
    n_segments : int
        Initial number of clusters (segments).
    n_components : int
        Latent dimension of the PPCA models.
    m : float
        Fuzzy exponent (:math:`m=2` makes the memberships equal to the EM
        posterior probabilities of the mixture).
    max_iter, tol : int, float
        Iteration control.
    merge : bool
        Apply compatible cluster merging after convergence.
    merge_threshold : float
        Minimal compatibility of two adjacent clusters for merging: the
        Krzanowski similarity of their PPCA subspaces times
        :math:`\\exp(-\\tfrac12\\Delta^2)`, where :math:`\\Delta` is the distance of
        their means in units of the average model standard deviation.
    min_weight : float
        Clusters whose total membership is below this fraction of the series
        length are removed before merging.
    lags : int
        Dynamic extension (lag-extended PPCA models).
    scale : bool
        Standardize the variables first.
    min_sigma_t : float
        Lower bound of the time spread of a cluster, as a fraction of the
        series length.

    Attributes
    ----------
    memberships_ : array (T, c)
        Fuzzy memberships, clusters ordered in time.
    centers_t_, sigmas_t_ : arrays (c,)
        Time centers and spreads of the segments.
    models_ : list of PPCAModel
    n_iter_ : int

    Examples
    --------
    >>> from mvtsa.datasets import make_correlation_switching
    >>> X, cps, _ = make_correlation_switching(n_segments=3, length=150, random_state=2)
    >>> seg = GGSegmenter(n_segments=3, n_components=1, merge=False).segment(X)
    >>> seg.memberships.shape
    (450, 3)
    """

    def __init__(self, n_segments: int = 4, n_components: int = 1, m: float = 2.0, max_iter: int = 100,
                 tol: float = 1e-5, merge: bool = True, merge_threshold: float = 0.85, lags: int = 0,
                 scale: bool = True, min_sigma_t: float = 0.005, min_weight: float = 0.02):
        self.n_segments = n_segments
        self.n_components = n_components
        self.m = m
        self.max_iter = max_iter
        self.tol = tol
        self.merge = merge
        self.merge_threshold = merge_threshold
        self.lags = lags
        self.scale = scale
        self.min_sigma_t = min_sigma_t
        self.min_weight = min_weight

    # ------------------------------------------------------------------ core
    def _fit_clusters(self, t, Z, U):
        T = len(t)
        c = U.shape[1]
        min_s = self.min_sigma_t * (t[-1] - t[0] + 1)
        prev = None
        n_it = 0
        for it in range(1, self.max_iter + 1):
            n_it = it
            W = U**self.m
            alpha = U.sum(0) / T
            vt = (W * t[:, None]).sum(0) / W.sum(0)
            st = np.sqrt((W * (t[:, None] - vt) ** 2).sum(0) / W.sum(0))
            st = np.maximum(st, min_s)
            models = [PPCAModel(self.n_components).fit(Z, weights=W[:, i] + 1e-12) for i in range(c)]
            L = np.empty((T, c))
            for i in range(c):
                lt = -0.5 * np.log(2 * np.pi * st[i] ** 2) - 0.5 * ((t - vt[i]) / st[i]) ** 2
                L[:, i] = np.log(max(alpha[i], 1e-300)) + lt + models[i].logpdf(Z)
            Lm = L / (self.m - 1.0)
            U = np.exp(Lm - _logsumexp(Lm, axis=1)[:, None])
            if prev is not None and np.max(np.abs(U - prev)) < self.tol:
                break
            prev = U
        self.n_iter_ = n_it
        return U, vt, st, models, L

    def _init_memberships(self, t, c):
        T = len(t)
        centers = (np.arange(c) + 0.5) * T / c
        s = T / c / 2.0
        L = -0.5 * ((t[:, None] - centers[None, :]) / s) ** 2
        return np.exp(L - _logsumexp(L, axis=1)[:, None])

    def _compatibility(self, i, j, vt, st, models):
        """Compatibility of two adjacent clusters: similarity of the PPCA
        subspaces times the similarity of the local operating points."""
        mi, mj = models[i], models[j]
        s_sub = krzanowski_similarity(mi.components_, mj.components_) if self.n_components > 0 else 1.0
        n = len(mi.mean_)
        var = 0.5 * (np.trace(mi.covariance_model_) + np.trace(mj.covariance_model_)) / n
        d2 = float(np.sum((mi.mean_ - mj.mean_) ** 2)) / max(var, 1e-12) / n
        return float(s_sub * np.exp(-0.5 * d2 * n))

    def _segment(self, X):
        Z = X
        if self.scale:
            sd = X.std(0)
            Z = (X - X.mean(0)) / np.where(sd < 1e-12, 1.0, sd)
        L = int(self.lags)
        if L:
            Z = dynamize(Z, L)
        T0 = X.shape[0]
        t = np.arange(L, T0, dtype=float)
        c = int(self.n_segments)
        U = self._init_memberships(t - L, c)
        U, vt, st, models, _ = self._fit_clusters(t, Z, U)
        history = [c]
        # drop degenerate clusters that hold (almost) no samples
        while U.shape[1] > 1:
            weight = U.sum(0)
            k = int(np.argmin(weight))
            if weight[k] >= max(self.min_weight * len(t), Z.shape[1] + 1):
                break
            order = np.argsort(vt)
            pos = int(np.flatnonzero(order == k)[0])
            nb = order[pos - 1] if pos > 0 else order[pos + 1]
            U2 = U.copy()
            U2[:, nb] += U2[:, k]
            U, vt, st, models, _ = self._fit_clusters(t, Z, np.delete(U2, k, axis=1))
            history.append(U.shape[1])
        if self.merge:
            while U.shape[1] > 1:
                order = np.argsort(vt)
                comp = [(self._compatibility(order[k], order[k + 1], vt, st, models), k) for k in range(len(order) - 1)]
                best, k = max(comp)
                if best < self.merge_threshold:
                    break
                i, j = order[k], order[k + 1]
                U2 = U.copy()
                U2[:, i] += U2[:, j]
                U2 = np.delete(U2, j, axis=1)
                U, vt, st, models, _ = self._fit_clusters(t, Z, U2)
                history.append(U.shape[1])
        order = np.argsort(vt)
        U, vt, st = U[:, order], vt[order], st[order]
        models = [models[i] for i in order]
        if L:
            U = np.vstack([np.repeat(U[:1], L, axis=0), U])
        self.memberships_, self.centers_t_, self.sigmas_t_, self.models_ = U, vt, st, models
        self.merge_history_ = history
        lab = monotone_labels(U)
        cps = np.flatnonzero(lab[1:] != lab[:-1]) + 1
        starts = np.concatenate([[0], cps])
        seg = Segmentation(cps, T0, labels=lab[starts], memberships=U,
                           meta={"method": "GGSegmenter", "n_clusters": U.shape[1], "lags": L})
        return seg

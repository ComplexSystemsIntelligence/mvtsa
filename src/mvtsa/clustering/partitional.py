"""Partitional clustering of time series collections.

* :class:`TimeSeriesKMeans` -- k-means with Euclidean averaging, DTW
  barycenter averaging (Petitjean et al., 2011) or soft-DTW barycenters
  (Cuturi and Blondel, 2017);
* :class:`KShape` -- k-Shape (Paparrizos and Gravano, 2015): shape-based
  distance and shape extraction by the leading eigenvector of a
  shift-aligned scatter matrix; in the comprehensive studies of Paparrizos
  and Reddy (2023, 2025) none of 80 methods outperformed it significantly;
* :class:`KMedoids` -- PAM (Kaufman and Rousseeuw, 1990) on any distance
  matrix, e.g. DTW, CBDTW or MDPLA;
* :class:`FuzzyCMedoids` -- relational fuzzy c-medoids (Krishnapuram et al.,
  2001), soft memberships from any distance matrix.
"""

from __future__ import annotations

import numpy as np

from .._base import as_collection, check_random_state
from ..distances import pairwise_distances
from ..preprocessing import resample_collection

__all__ = ["TimeSeriesKMeans", "KShape", "KMedoids", "FuzzyCMedoids"]


class _ClusterMixin:
    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class TimeSeriesKMeans(_ClusterMixin):
    """k-means for time series.

    Parameters
    ----------
    n_clusters : int
    metric : {"euclidean", "dtw", "soft_dtw"}
        Assignment distance; the centroid is the mean, the DBA average or the
        soft-DTW barycenter, respectively.
    max_iter, n_init : int
    window : DTW window (metric "dtw").
    gamma : float
        Soft-DTW smoothing.
    random_state : int, optional

    Attributes
    ----------
    cluster_centers_ : list of arrays
    labels_ : array
    inertia_ : float
    """

    def __init__(self, n_clusters: int = 3, metric: str = "euclidean", max_iter: int = 20, n_init: int = 2,
                 window=None, gamma: float = 1.0, random_state=None):
        self.n_clusters = n_clusters
        self.metric = metric
        self.max_iter = max_iter
        self.n_init = n_init
        self.window = window
        self.gamma = gamma
        self.random_state = random_state

    def _dist(self, x, c):
        from ..warping import dtw, soft_dtw_divergence

        if self.metric == "euclidean":
            return float(np.sum((x - c) ** 2))
        if self.metric == "dtw":
            return dtw(x, c, window=self.window)
        if self.metric == "soft_dtw":
            return soft_dtw_divergence(x, c, self.gamma)
        raise ValueError(f"unknown metric {self.metric!r}")

    def _center(self, members, init):
        from ..warping import dba, soft_dtw_barycenter

        if self.metric == "euclidean":
            return np.mean(np.stack(members), axis=0)
        if self.metric == "dtw":
            return dba(members, n_iter=5, init=init, window=self.window)
        return soft_dtw_barycenter(members, self.gamma, init=init, max_iter=30)

    def _run(self, C, rng):
        n = len(C)
        idx = [int(rng.integers(n))]
        D = np.array([self._dist(x, C[idx[0]]) for x in C])
        for _ in range(1, self.n_clusters):  # k-means++ seeding
            p = D / D.sum() if D.sum() > 0 else np.full(n, 1.0 / n)
            j = int(rng.choice(n, p=p))
            idx.append(j)
            D = np.minimum(D, [self._dist(x, C[j]) for x in C])
        centers = [C[i].copy() for i in idx]
        labels = None
        for _ in range(self.max_iter):
            dist = np.array([[self._dist(x, c) for c in centers] for x in C])
            new = dist.argmin(1)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            for k in range(self.n_clusters):
                mem = [C[i] for i in np.flatnonzero(labels == k)]
                if mem:
                    centers[k] = self._center(mem, centers[k])
        dist = np.array([[self._dist(x, c) for c in centers] for x in C])
        labels = dist.argmin(1)
        return float(dist[np.arange(n), labels].sum()), labels, centers

    def fit(self, X, y=None):
        C = as_collection(X)
        if self.metric == "euclidean":
            C = list(resample_collection(C))
        self._equal_length = len(C[0]) if self.metric == "euclidean" else None
        rng = check_random_state(self.random_state)
        best = None
        for _ in range(max(1, self.n_init)):
            r = self._run(C, rng)
            if best is None or r[0] < best[0]:
                best = r
        self.inertia_, self.labels_, self.cluster_centers_ = best
        return self

    def predict(self, X):
        from ..preprocessing import resample

        C = as_collection(X)
        if self._equal_length:
            C = [resample(x, self._equal_length) for x in C]
        return np.array([int(np.argmin([self._dist(x, c) for c in self.cluster_centers_])) for x in C])


def _zn(x):
    sd = x.std(0)
    return (x - x.mean(0)) / np.where(sd < 1e-12, 1.0, sd)


class KShape(_ClusterMixin):
    """k-Shape clustering (Paparrizos and Gravano, 2015).

    Series are z-normalized and resampled to a common length; the distance
    is the shape-based distance (SBD); centroids are extracted as the
    leading eigenvector of :math:`Q^{\\mathsf T}S^{\\mathsf T}SQ` of the members
    aligned to the current centroid (per channel for multivariate data, with
    the shift shared by the channels).
    """

    def __init__(self, n_clusters: int = 3, max_iter: int = 30, n_init: int = 2, random_state=None):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.n_init = n_init
        self.random_state = random_state

    @staticmethod
    def _align(x, c):
        from ..warping import sbd

        # sbd(c, x) maximizes sum_t c[t + s] x[t]: x shifted right by s matches c
        d, s = sbd(c, x, return_shift=True)
        T = len(x)
        out = np.zeros_like(x)
        if s >= 0:
            out[s:] = x[: T - s]
        else:
            out[: T + s] = x[-s:]
        return d, out

    def _extract(self, members, c):
        T, n = c.shape
        aligned = [self._align(x, c)[1] if np.any(c) else x for x in members]
        new = np.zeros_like(c)
        Q = np.eye(T) - np.ones((T, T)) / T
        for k in range(n):
            S = np.array([a[:, k] for a in aligned])
            M = Q.T @ (S.T @ S) @ Q
            w, V = np.linalg.eigh(M)
            v = V[:, -1]
            if np.linalg.norm(S[0] - v) > np.linalg.norm(S[0] + v):
                v = -v
            new[:, k] = v
        return _zn(new)

    def _run(self, C, rng):
        from ..warping import sbd

        N = len(C)
        labels = rng.integers(0, self.n_clusters, N)
        centers = [np.zeros_like(C[0]) for _ in range(self.n_clusters)]
        for _ in range(self.max_iter):
            for k in range(self.n_clusters):
                mem = [C[i] for i in np.flatnonzero(labels == k)]
                if mem:
                    centers[k] = self._extract(mem, centers[k])
                else:
                    centers[k] = C[int(rng.integers(N))].copy()
            D = np.array([[sbd(x, c) for c in centers] for x in C])
            new = D.argmin(1)
            if np.array_equal(new, labels):
                break
            labels = new
        D = np.array([[sbd(x, c) for c in centers] for x in C])
        labels = D.argmin(1)
        return float(D[np.arange(N), labels].sum()), labels, centers

    def fit(self, X, y=None):
        C = [_zn(x) for x in resample_collection(as_collection(X))]
        rng = check_random_state(self.random_state)
        best = None
        for _ in range(max(1, self.n_init)):
            r = self._run(C, rng)
            if best is None or r[0] < best[0]:
                best = r
        self.inertia_, self.labels_, self.cluster_centers_ = best
        return self


def _as_distance_matrix(X, metric, **kw):
    if isinstance(metric, str) and metric == "precomputed":
        D = np.asarray(X, float)
        if D.ndim != 2 or D.shape[0] != D.shape[1]:
            raise ValueError("a precomputed distance matrix must be square")
        return D
    return pairwise_distances(X, metric=metric, **kw)


class KMedoids(_ClusterMixin):
    """k-medoids by PAM (BUILD + SWAP) on a distance matrix.

    Parameters
    ----------
    n_clusters : int
    metric : str, callable, object with ``pairwise`` or ``"precomputed"``
    max_iter : int
    metric_params : dict, optional

    Attributes
    ----------
    medoid_indices_ : array
    labels_ : array
    inertia_ : float
    """

    def __init__(self, n_clusters: int = 3, metric="dtw", max_iter: int = 100, metric_params: dict | None = None):
        self.n_clusters = n_clusters
        self.metric = metric
        self.max_iter = max_iter
        self.metric_params = metric_params

    def fit(self, X, y=None):
        D = _as_distance_matrix(X, self.metric, **(self.metric_params or {}))
        self.distance_matrix_ = D
        n = len(D)
        k = min(self.n_clusters, n)
        med = [int(np.argmin(D.sum(1)))]
        best = D[:, med[0]].copy()
        for _ in range(1, k):  # BUILD
            gains = [np.sum(np.maximum(best - D[:, j], 0)) if j not in med else -1 for j in range(n)]
            j = int(np.argmax(gains))
            med.append(j)
            best = np.minimum(best, D[:, j])
        for _ in range(self.max_iter):  # SWAP
            improved = False
            cur = D[:, med].min(1).sum()
            for mi in range(k):
                for h in range(n):
                    if h in med:
                        continue
                    trial = med.copy()
                    trial[mi] = h
                    c = D[:, trial].min(1).sum()
                    if c < cur - 1e-12:
                        med, cur, improved = trial, c, True
            if not improved:
                break
        self.medoid_indices_ = np.array(med)
        self.labels_ = np.argmin(D[:, med], axis=1)
        self.inertia_ = float(D[np.arange(n), self.medoid_indices_[self.labels_]].sum())
        return self


class FuzzyCMedoids(_ClusterMixin):
    """Relational fuzzy c-medoids (Krishnapuram, Joshi, Nasraoui and Yi, 2001).

    Memberships :math:`u_{ik}\\propto d(x_k,m_i)^{-1/(m-1)}` with medoids
    :math:`m_i` updated to minimize :math:`\\sum_k u_{ik}^m d(x_k,x_j)`.

    Attributes
    ----------
    memberships_ : array (N, c)
    medoid_indices_, labels_ : arrays
    """

    def __init__(self, n_clusters: int = 3, m: float = 2.0, metric="dtw", max_iter: int = 100, metric_params=None,
                 random_state=None):
        self.n_clusters = n_clusters
        self.m = m
        self.metric = metric
        self.max_iter = max_iter
        self.metric_params = metric_params
        self.random_state = random_state

    def fit(self, X, y=None):
        D = _as_distance_matrix(X, self.metric, **(self.metric_params or {}))
        n = len(D)
        rng = check_random_state(self.random_state)
        med = KMedoids(self.n_clusters, "precomputed").fit(D).medoid_indices_.tolist() if n > self.n_clusters \
            else list(range(n))
        U = None
        for _ in range(self.max_iter):
            Dm = np.maximum(D[:, med], 1e-12)
            W = Dm ** (-1.0 / (self.m - 1))
            U = W / W.sum(1, keepdims=True)
            for i in range(len(med)):
                Ui = U[:, i] ** self.m
                med_new = int(np.argmin(Ui @ D))
                med[i] = med_new
            if len(set(med)) < len(med):  # keep medoids distinct
                free = [j for j in rng.permutation(n) if j not in med]
                for i in range(len(med)):
                    if med.count(med[i]) > 1:
                        med[i] = free.pop()
            Dm2 = np.maximum(D[:, med], 1e-12)
            W2 = Dm2 ** (-1.0 / (self.m - 1))
            U2 = W2 / W2.sum(1, keepdims=True)
            if np.max(np.abs(U2 - U)) < 1e-6:
                U = U2
                break
        self.memberships_ = U
        self.medoid_indices_ = np.array(med)
        self.labels_ = U.argmax(1)
        return self

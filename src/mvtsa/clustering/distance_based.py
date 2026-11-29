"""Distance- and graph-based clustering of collections, and consensus.

Every method accepts a collection with a metric (name, callable, or a
fitted segment-level measure such as :class:`~mvtsa.warping.CBDTW`) or a
precomputed distance matrix.

* :class:`HierarchicalClustering` -- agglomerative clustering (SciPy linkage)
  with the dendrogram kept for visualization;
* :class:`SpectralClustering` -- spectral clustering of a Gaussian affinity
  of the distances (Ng, Jordan and Weiss, 2002), or of the global alignment
  kernel (Cuturi, 2011);
* :class:`DensityClustering` -- DBSCAN (Ester et al., 1996) or HDBSCAN
  (Campello, Moulavi and Sander, 2013) on the distance matrix;
* :class:`ConsensusClustering` -- the co-association (evidence accumulation)
  consensus of several partitions (Fred and Jain, 2005).
"""

from __future__ import annotations

import numpy as np

from .partitional import _as_distance_matrix, _ClusterMixin

__all__ = ["HierarchicalClustering", "SpectralClustering", "DensityClustering", "ConsensusClustering",
           "coassociation_matrix"]


class HierarchicalClustering(_ClusterMixin):
    """Agglomerative clustering on a distance matrix.

    Parameters
    ----------
    n_clusters : int, optional
    distance_threshold : float, optional
    linkage : {"average", "complete", "single", "weighted", "ward"}
    metric : str, callable, object with ``pairwise`` or ``"precomputed"``

    Attributes
    ----------
    linkage_matrix_ : array
        SciPy linkage matrix (dendrogram).
    labels_ : array
    """

    def __init__(self, n_clusters: int | None = 3, distance_threshold: float | None = None, linkage: str = "average",
                 metric="dtw", metric_params: dict | None = None):
        self.n_clusters = n_clusters
        self.distance_threshold = distance_threshold
        self.linkage = linkage
        self.metric = metric
        self.metric_params = metric_params

    def fit(self, X, y=None):
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        D = _as_distance_matrix(X, self.metric, **(self.metric_params or {}))
        self.distance_matrix_ = D
        Z = linkage(squareform((D + D.T) / 2, checks=False), method=self.linkage)
        self.linkage_matrix_ = Z
        if self.n_clusters is not None:
            self.labels_ = fcluster(Z, t=self.n_clusters, criterion="maxclust") - 1
        else:
            self.labels_ = fcluster(Z, t=self.distance_threshold, criterion="distance") - 1
        return self


class SpectralClustering(_ClusterMixin):
    """Spectral clustering of time series.

    Parameters
    ----------
    n_clusters : int
    metric : distance (an affinity :math:`\\exp(-d^2/(2\\sigma^2))` is built
        with the median heuristic for :math:`\\sigma`) or ``"gak"`` (the global
        alignment kernel is used directly as affinity).
    """

    def __init__(self, n_clusters: int = 3, metric="dtw", metric_params: dict | None = None, random_state=0):
        self.n_clusters = n_clusters
        self.metric = metric
        self.metric_params = metric_params
        self.random_state = random_state

    def fit(self, X, y=None):
        from sklearn.cluster import SpectralClustering as SC

        if self.metric == "gak":
            from ..distances import pairwise_distances
            from ..warping import gak

            K = pairwise_distances(X, metric=lambda a, b: gak(a, b, **(self.metric_params or {})))
            np.fill_diagonal(K, 1.0)
            Aff = K
        else:
            D = _as_distance_matrix(X, self.metric, **(self.metric_params or {}))
            sig = np.median(D[D > 0]) if np.any(D > 0) else 1.0
            Aff = np.exp(-(D**2) / (2 * sig**2))
        self.affinity_matrix_ = Aff
        self.labels_ = SC(self.n_clusters, affinity="precomputed", random_state=self.random_state).fit_predict(Aff)
        return self


class DensityClustering(_ClusterMixin):
    """DBSCAN or HDBSCAN on a time series distance matrix (label -1 = noise).

    Parameters
    ----------
    method : {"hdbscan", "dbscan"}
    eps : float, optional
        DBSCAN radius (default: the 10 % quantile of the distances).
    min_samples : int
    """

    def __init__(self, method: str = "hdbscan", eps: float | None = None, min_samples: int = 3, metric="dtw",
                 metric_params: dict | None = None):
        self.method = method
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.metric_params = metric_params

    def fit(self, X, y=None):
        D = _as_distance_matrix(X, self.metric, **(self.metric_params or {}))
        if self.method == "dbscan":
            from sklearn.cluster import DBSCAN

            eps = self.eps if self.eps is not None else float(np.quantile(D[np.triu_indices_from(D, 1)], 0.1))
            self.labels_ = DBSCAN(eps=eps, min_samples=self.min_samples, metric="precomputed").fit_predict(D)
        elif self.method == "hdbscan":
            from sklearn.cluster import HDBSCAN

            self.labels_ = HDBSCAN(min_cluster_size=max(2, self.min_samples), metric="precomputed", copy=True).fit_predict(D)
        else:
            raise ValueError("method must be 'hdbscan' or 'dbscan'")
        return self


def coassociation_matrix(partitions) -> np.ndarray:
    """Fraction of partitions in which two objects share a cluster (noise
    labels -1 never co-occur)."""
    P = np.asarray(partitions)
    n = P.shape[1]
    M = np.zeros((n, n))
    for p in P:
        same = (p[:, None] == p[None, :]) & (p[:, None] >= 0)
        M += same
    return M / len(P)


class ConsensusClustering(_ClusterMixin):
    """Evidence-accumulation consensus of several clusterings.

    Parameters
    ----------
    clusterers : list of clusterers, or ``None`` when partitions are given
        to :meth:`fit_partitions`.
    n_clusters : int
    linkage : str
        Linkage of the agglomerative clustering of ``1 - co-association``.
    """

    def __init__(self, clusterers=None, n_clusters: int = 3, linkage: str = "average"):
        self.clusterers = clusterers
        self.n_clusters = n_clusters
        self.linkage = linkage

    def fit_partitions(self, partitions):
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        M = coassociation_matrix(partitions)
        self.coassociation_ = M
        Z = linkage(squareform(1 - M, checks=False), method=self.linkage)
        self.linkage_matrix_ = Z
        self.labels_ = fcluster(Z, t=self.n_clusters, criterion="maxclust") - 1
        return self

    def fit(self, X, y=None):
        parts = [c.fit_predict(X) for c in self.clusterers]
        self.partitions_ = np.array(parts)
        return self.fit_partitions(parts)

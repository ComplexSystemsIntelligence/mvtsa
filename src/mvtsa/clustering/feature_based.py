"""Feature-based, segment-based and trajectory clustering.

* :class:`FeatureClustering` -- interpretable features (or path signatures)
  followed by any vector clusterer;
* :class:`SegmentClustering` -- clusters the *segments* of one or many
  series by the similarity of their local models, which builds a library of
  operating regimes across batches, runs or patients (in the spirit of the
  PCA-similarity clustering of Singhal and Seborg, 2005; any segment
  distance of :func:`~mvtsa.segmentation.segment_distance_matrix` can be
  used);
* :class:`TrajectoryClustering` -- clustering of objects that move in a
  common phase space by the preservation of their neighbourhoods over time,
  following the idea of Tarcsay, Abonyi and Németh (2025): objects whose
  nearest neighbours stay the same along the observation period form a
  cluster; a second variant uses the similarity of whole trajectories.
"""

from __future__ import annotations

import numpy as np

from .._base import as_collection
from .partitional import _ClusterMixin

__all__ = ["FeatureClustering", "SegmentClustering", "TrajectoryClustering", "neighborhood_preservation"]


class FeatureClustering(_ClusterMixin):
    """Cluster series by feature vectors.

    Parameters
    ----------
    clusterer : scikit-learn clusterer, optional (default KMeans(3))
    features : {"catch", "signature"} or callable ``f(x) -> vector``
    signature_depth : int
    """

    def __init__(self, clusterer=None, features="catch", signature_depth: int = 2):
        self.clusterer = clusterer
        self.features = features
        self.signature_depth = signature_depth

    def transform(self, X) -> np.ndarray:
        from ..representation.features import feature_matrix, signature_features

        C = as_collection(X)
        if callable(self.features):
            F = np.array([np.ravel(self.features(x)) for x in C])
        elif self.features == "signature":
            F = np.array([signature_features(x, self.signature_depth) for x in C])
        else:
            F = feature_matrix(C, standardize=False).to_numpy()
        self._mu = F.mean(0) if not hasattr(self, "_mu") else self._mu
        sd = F.std(0)
        self._sd = np.where(sd < 1e-12, 1.0, sd) if not hasattr(self, "_sd") else self._sd
        return (F - self._mu) / self._sd

    def fit(self, X, y=None):
        from sklearn.base import clone
        from sklearn.cluster import KMeans

        for a in ("_mu", "_sd"):
            if hasattr(self, a):
                delattr(self, a)
        F = self.transform(X)
        self.features_ = F
        est = clone(self.clusterer) if self.clusterer is not None else KMeans(3, n_init=10, random_state=0)
        self.estimator_ = est.fit(F)
        self.labels_ = est.labels_
        return self


class SegmentClustering(_ClusterMixin):
    """Cluster the segments of a collection into recurring regimes.

    Parameters
    ----------
    segmenter : segmenter object (applied to every series)
    n_clusters : int
    descriptor, metric : see :func:`~mvtsa.segmentation.segment_descriptors`
        and :func:`~mvtsa.segmentation.segment_distance_matrix`
    linkage : str

    Attributes
    ----------
    segmentations_ : list of Segmentation (with state labels)
    segment_index_ : list of (series, segment) pairs, one per clustered segment
    labels_ : array
        Regime of every segment (aligned with ``segment_index_``).
    """

    def __init__(self, segmenter=None, n_clusters: int = 3, descriptor: str = "gaussian", metric: str = "gaussian_w2",
                 linkage: str = "average", n_components: int = 2):
        self.segmenter = segmenter
        self.n_clusters = n_clusters
        self.descriptor = descriptor
        self.metric = metric
        self.linkage = linkage
        self.n_components = n_components

    def fit(self, X, y=None):
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        from ..segmentation import BottomUp, segment_descriptors, segment_distance_matrix

        C = as_collection(X)
        allX = np.vstack(C)
        mu, sd = allX.mean(0), np.where(allX.std(0) < 1e-12, 1.0, allX.std(0))
        segs, desc, index = [], [], []
        for k, x in enumerate(C):
            z = (x - mu) / sd
            seg = (self.segmenter or BottomUp("normal", n_segments=5, initial_size=max(10, 3 * x.shape[1]))).segment(z)
            segs.append(seg)
            d = segment_descriptors(z, seg, self.descriptor, self.n_components, scale=False)
            desc.extend(d)
            index.extend((k, i) for i in range(seg.n_segments))
        D = segment_distance_matrix(desc, self.metric)
        Z = linkage(squareform(D, checks=False), method=self.linkage)
        lab = fcluster(Z, t=self.n_clusters, criterion="maxclust") - 1
        self.distance_matrix_, self.linkage_matrix_ = D, Z
        self.segment_index_ = index
        self.labels_ = lab
        out = []
        pos = 0
        for seg in segs:
            out.append(seg.with_labels(lab[pos: pos + seg.n_segments]))
            pos += seg.n_segments
        self.segmentations_ = out
        return self


def neighborhood_preservation(trajectories, k: int = 5) -> np.ndarray:
    """Mean Jaccard similarity of the k-nearest-neighbour sets of every pair
    of objects along time.

    ``trajectories`` is an array ``(N, T, d)`` of N objects observed at T
    times in a d-dimensional phase space. Entry ``(i, j)`` is the fraction of
    time steps at which ``j`` is among the ``k`` nearest neighbours of ``i``
    (symmetrized), a measure of how persistently two objects move together.
    """
    from scipy.spatial import cKDTree

    P = np.asarray(trajectories, float)
    N, T = P.shape[:2]
    k = min(k, N - 1)
    M = np.zeros((N, N))
    for t in range(T):
        _, idx = cKDTree(P[:, t]).query(P[:, t], k=k + 1)
        for i in range(N):
            M[i, idx[i, 1:]] += 1
    M /= T
    return (M + M.T) / 2


class TrajectoryClustering(_ClusterMixin):
    """Clustering of objects moving in a common phase space.

    Parameters
    ----------
    method : {"neighborhood", "trajectory"}
        ``"neighborhood"``: DBSCAN on :math:`1-` the neighbourhood-preservation
        similarity (objects that stay neighbours over the observation
        period); ``"trajectory"``: DBSCAN on the mean Euclidean distance of
        the trajectories (objects with similar movement patterns).
    k : int
        Neighbourhood size.
    eps : float, optional
        DBSCAN radius (default: 0.5 for ``"neighborhood"``, i.e. neighbours in
        at least half of the time steps; the 20 % quantile of the
        dissimilarities for ``"trajectory"``).
    min_samples : int
    window : int, optional
        If given, the analysis is repeated in consecutive windows of this
        many time steps and ``labels_window_`` holds the labels per window
        (the temporal evolution of the clusters).
    """

    def __init__(self, method: str = "neighborhood", k: int = 5, eps: float | None = None, min_samples: int = 3,
                 window: int | None = None):
        self.method = method
        self.k = k
        self.eps = eps
        self.min_samples = min_samples
        self.window = window

    def _labels(self, P):
        from sklearn.cluster import DBSCAN

        if self.method == "neighborhood":
            D = 1.0 - neighborhood_preservation(P, self.k)
        elif self.method == "trajectory":
            diff = P[:, None, :, :] - P[None, :, :, :]
            D = np.sqrt((diff**2).sum(-1)).mean(-1)
        else:
            raise ValueError("method must be 'neighborhood' or 'trajectory'")
        np.fill_diagonal(D, 0.0)
        if self.eps is not None:
            eps = self.eps
        elif self.method == "neighborhood":
            eps = 0.5
        else:
            eps = float(np.quantile(D[np.triu_indices_from(D, 1)], 0.2))
        return DBSCAN(eps=max(eps, 1e-9), min_samples=self.min_samples, metric="precomputed").fit_predict(D), D

    def fit(self, X, y=None):
        P = np.asarray(X, float)
        if P.ndim == 2:
            P = P[:, :, None]
        self.labels_, self.distance_matrix_ = self._labels(P)
        if self.window:
            T = P.shape[1]
            self.labels_window_ = [self._labels(P[:, a:a + self.window])[0]
                                   for a in range(0, T - self.window + 1, self.window)]
        return self

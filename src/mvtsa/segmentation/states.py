"""State detection: segments that recur get the same label.

* :class:`StateSegmenter` -- segment, describe every segment by a local
  model, cluster the segment models: the clustering of multivariate
  time-series windows by the similarity of their PCA models (Singhal and
  Seborg, 2005), generalized to any segmenter, segment descriptor and
  distance;
* :class:`SparseGaussianStateSegmenter` -- every state is a Gaussian on
  short stacked windows with a sparse precision matrix (graphical lasso) and
  the state sequence is decoded with a switching penalty, as in the
  Toeplitz inverse covariance-based clustering (TICC) of Hallac et al.
  (2017); the block-Toeplitz constraint of TICC is not imposed.
"""

from __future__ import annotations

import numpy as np

from .._base import BaseSegmenter, Segmentation, check_random_state

__all__ = ["StateSegmenter", "SparseGaussianStateSegmenter", "segment_descriptors", "segment_distance_matrix"]


def segment_descriptors(X, segmentation, kind: str = "gaussian", n_components: int = 2, scale: bool = True):
    """Local model of every segment.

    ``kind="gaussian"`` returns ``(mean, covariance)`` pairs, ``"pca"``
    ``(mean, loadings, eigenvalues)``, ``"mean"`` the mean vectors.
    """
    A = np.asarray(X, float)
    if A.ndim == 1:
        A = A[:, None]
    if scale:
        sd = A.std(0)
        A = (A - A.mean(0)) / np.where(sd < 1e-12, 1.0, sd)
    out = []
    for a, b in segmentation.segments:
        S = A[a:b]
        mu = S.mean(0)
        C = np.cov(S.T, bias=True).reshape(A.shape[1], A.shape[1]) if len(S) > 1 else np.eye(A.shape[1]) * 1e-6
        if kind == "gaussian":
            out.append((mu, C))
        elif kind == "pca":
            lam, U = np.linalg.eigh(C)
            o = np.argsort(lam)[::-1]
            out.append((mu, U[:, o[:n_components]], np.clip(lam[o], 0, None)))
        elif kind == "mean":
            out.append(mu)
        else:
            raise ValueError(f"unknown descriptor {kind!r}")
    return out


def segment_distance_matrix(descriptors, metric: str = "gaussian_w2", mean_weight: float = 1.0) -> np.ndarray:
    """Pairwise distances of segment descriptors.

    Metrics: ``"gaussian_w2"`` (2-Wasserstein of the Gaussians),
    ``"jeffreys"`` (symmetric KL), ``"log_euclidean"`` (covariances only),
    ``"krzanowski"`` (:math:`1-s_{PCA}` plus ``mean_weight`` times the squared
    mean distance; PCA descriptors), ``"euclidean"`` (means).
    """
    from ..representation.pca_models import krzanowski_similarity
    from ..representation.spd import gaussian_jeffreys_divergence, gaussian_w2_distance, log_euclidean_distance

    m = len(descriptors)
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            a, b = descriptors[i], descriptors[j]
            if metric == "gaussian_w2":
                d = gaussian_w2_distance(a[0], a[1], b[0], b[1])
            elif metric == "jeffreys":
                d = gaussian_jeffreys_divergence(a[0], a[1], b[0], b[1])
            elif metric == "log_euclidean":
                d = log_euclidean_distance(a[1], b[1])
            elif metric == "krzanowski":
                d = 1.0 - krzanowski_similarity(a[1], b[1]) + mean_weight * float(np.mean((a[0] - b[0]) ** 2))
            elif metric == "euclidean":
                d = float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
            else:
                raise ValueError(f"unknown metric {metric!r}")
            D[i, j] = D[j, i] = d
    return D


class StateSegmenter(BaseSegmenter):
    """Segment-then-cluster state detection.

    Parameters
    ----------
    segmenter : segmenter object
        Any segmenter of the package (default: bottom-up with the Gaussian
        cost and ``n_segments=20``).
    n_states : int, optional
        Number of states; alternatively ``distance_threshold``.
    descriptor : {"gaussian", "pca", "mean"}
    metric : str
        See :func:`segment_distance_matrix`.
    linkage : {"average", "complete", "single", "ward"}
        Agglomerative clustering of the segment models (Ward only with the
        Euclidean metric on means).
    distance_threshold : float, optional
    merge_adjacent : bool
        Merge consecutive segments that received the same state.
    min_length : int or float, optional
        Segments shorter than this (default: half the mean segment length)
        do not take part in the clustering --
        they are typically transitions -- and receive the state of the
        nearest cluster afterwards. A float is a fraction of the mean segment
        length.

    Attributes
    ----------
    base_segmentation_ : Segmentation
    distance_matrix_ : array
    linkage_matrix_ : array
        SciPy linkage of the segment models (for dendrograms).
    """

    def __init__(self, segmenter=None, n_states: int | None = 3, descriptor: str = "gaussian",
                 metric: str = "gaussian_w2", linkage: str = "average", distance_threshold: float | None = None,
                 merge_adjacent: bool = True, n_components: int = 2, min_length=0.5):
        self.segmenter = segmenter
        self.n_states = n_states
        self.descriptor = descriptor
        self.metric = metric
        self.linkage = linkage
        self.distance_threshold = distance_threshold
        self.merge_adjacent = merge_adjacent
        self.n_components = n_components
        self.min_length = min_length

    def _segment(self, X):
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        from .search import BottomUp

        seg = (self.segmenter or BottomUp("normal", n_segments=20, initial_size=max(10, 3 * X.shape[1]))).segment(X)
        self.base_segmentation_ = seg
        desc = segment_descriptors(X, seg, self.descriptor, self.n_components)
        D = segment_distance_matrix(desc, self.metric)
        self.distance_matrix_ = D
        lens = seg.lengths
        ml = self.min_length
        thr = 0 if ml is None else (float(ml) * np.mean(lens) if isinstance(ml, float) else int(ml))
        core = np.flatnonzero(lens >= thr)
        if len(core) < 2:
            core = np.arange(seg.n_segments)
        if seg.n_segments == 1:
            labels = np.zeros(1, int)
            self.linkage_matrix_ = None
        else:
            Dc = D[np.ix_(core, core)]
            Z = linkage(squareform(Dc, checks=False), method=self.linkage) if len(core) > 1 else None
            self.linkage_matrix_ = Z
            if Z is None:
                lab_core = np.zeros(len(core), int)
            elif self.n_states is not None:
                lab_core = fcluster(Z, t=min(self.n_states, len(core)), criterion="maxclust") - 1
            else:
                lab_core = fcluster(Z, t=self.distance_threshold, criterion="distance") - 1
            labels = np.empty(seg.n_segments, int)
            labels[core] = lab_core
            rest = np.setdiff1d(np.arange(seg.n_segments), core)
            for i in rest:  # nearest cluster by average distance
                ks = np.unique(lab_core)
                avg = [D[i, core[lab_core == k]].mean() for k in ks]
                labels[i] = ks[int(np.argmin(avg))]
        out = seg.with_labels(labels)
        if self.merge_adjacent:
            out = Segmentation.from_labels(out.to_labels(states=True))
            # keep state numbering of the clustering
            starts = np.r_[0, out.change_points]
            out.labels = seg.with_labels(labels).to_labels(states=True)[starts]
        out.meta.update({"method": "StateSegmenter", "metric": self.metric})
        return out


class SparseGaussianStateSegmenter(BaseSegmenter):
    """TICC-style state detection with sparse Gaussian window models.

    Every sample ``t`` is represented by the stacked window
    :math:`[x_{t-w+1},\\dots,x_t]`; every state is a Gaussian whose precision
    matrix is estimated by the graphical lasso (Friedman, Hastie and
    Tibshirani, 2008), which exposes the conditional dependencies of the
    variables across the window. States are assigned by dynamic programming
    with a penalty ``beta`` for every switch (Hallac et al., 2017), and the
    models are re-estimated until the assignment is stable.

    Parameters
    ----------
    n_states : int
    window : int
    alpha : float
        Graphical-lasso sparsity.
    beta : float
        Switching penalty (larger = longer segments).
    max_iter : int
    random_state : int, optional
    """

    def __init__(self, n_states: int = 3, window: int = 3, alpha: float = 0.05, beta: float = 50.0, max_iter: int = 10,
                 random_state=0):
        self.n_states = n_states
        self.window = window
        self.alpha = alpha
        self.beta = beta
        self.max_iter = max_iter
        self.random_state = random_state

    @staticmethod
    def _decode(nll, beta):
        T, K = nll.shape
        D = np.empty((T, K))
        P = np.zeros((T, K), dtype=int)
        D[0] = nll[0]
        for t in range(1, T):
            stay = D[t - 1]
            jump = D[t - 1].min() + beta
            arg = int(D[t - 1].argmin())
            better = stay <= jump
            D[t] = np.where(better, stay, jump) + nll[t]
            P[t] = np.where(better, np.arange(K), arg)
        s = np.empty(T, dtype=int)
        s[-1] = int(D[-1].argmin())
        for t in range(T - 1, 0, -1):
            s[t - 1] = P[t, s[t]]
        return s

    def _segment(self, X):
        import warnings

        from sklearn.cluster import KMeans
        from sklearn.covariance import GraphicalLasso

        A = X
        sd = A.std(0)
        A = (A - A.mean(0)) / np.where(sd < 1e-12, 1.0, sd)
        T, n = A.shape
        w = int(self.window)
        pad = np.vstack([np.repeat(A[:1], w - 1, axis=0), A])
        W = np.hstack([pad[k: k + T] for k in range(w)])
        rng = check_random_state(self.random_state)
        K = int(self.n_states)
        lab = KMeans(K, n_init=5, random_state=int(rng.integers(2**31 - 1))).fit_predict(W)
        d = W.shape[1]
        for it in range(int(self.max_iter)):
            nll = np.full((T, K), 1e6)
            models = []
            for k in range(K):
                Wk = W[lab == k]
                if len(Wk) < d + 2:
                    models.append(None)
                    continue
                mu = Wk.mean(0)
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        gl = GraphicalLasso(alpha=self.alpha, max_iter=300, tol=1e-3).fit(Wk - mu)
                    P = gl.precision_
                except Exception:  # noqa: BLE001 - ill-conditioned clusters fall back to ridge
                    C = np.cov((Wk - mu).T) + 1e-2 * np.eye(d)
                    P = np.linalg.inv(C)
                sign, logdet = np.linalg.slogdet(P)
                Dv = W - mu
                nll[:, k] = 0.5 * (np.einsum("ti,ij,tj->t", Dv, P, Dv) - logdet)
                models.append((mu, P))
            new = self._decode(nll, self.beta)
            self.n_iter_ = it + 1
            if np.array_equal(new, lab):
                break
            lab = new
        self.models_ = models
        self.states_ = lab
        seg = Segmentation.from_labels(lab, meta={"method": "SparseGaussianStateSegmenter"})
        starts = np.r_[0, seg.change_points]
        seg.labels = lab[starts]
        return seg

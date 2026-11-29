"""Segment-level elastic similarity: correlation-based dynamic time warping.

The elastic measures of Bankó and Abonyi compare *segments* instead of
samples:

* **DTW of segmented series** (Bankó and Abonyi, 2010) -- every series is
  segmented and DTW aligns the sequences of segment descriptors;
* **correlation-based DTW, CBDTW** (Bankó and Abonyi, 2012; Bankó, 2015,
  thesis I) -- multivariate series are segmented by the homogeneity of their
  correlation structure (PCA :math:`Q` or :math:`T^2` costs) and the local
  dissimilarity of DTW is :math:`1-s_{PCA}` between the PCA models of two
  segments; the measure is elastic in time *and* sensitive to the
  alternation of the correlation structure;
* **process-dynamics-aware CBDTW** (Bankó, 2015, thesis II) -- the same
  with dynamic PCA (``lags > 0``);
* **SEGPCA** -- the segment-wise PCA similarity without warping, the
  baseline of the validation of CBDTW;
* **MPLA, SPLA and MDPLA** (Bankó and Abonyi, 2009, 2015; Bankó, 2015,
  thesis III) -- for piecewise linear approximations, the mean-based, the
  slope-angle-based and the mixed dissimilarity of PLA segments; the mixed
  measure shortens the warping path and makes global constraints
  unnecessary (see :func:`~mvtsa.warping.diagnostics.tightness_of_warping`).

Extensions introduced in mvtsa: Riemannian local dissimilarities of the
segment covariance matrices (log-Euclidean, affine-invariant,
Bures--Wasserstein, Gaussian 2-Wasserstein), Grassmann distances of the
principal subspaces, and a *multivariate mixed segment dissimilarity*
(:class:`MixedSegmentDistance`) that generalizes MDPLA to weighted
combinations of the level, trend, correlation structure, scale and duration
of multivariate segments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._base import Segmentation, as_collection, as_series
from ..preprocessing import dynamize
from ..representation.pca_models import (
    chordal_distance,
    eros_similarity,
    grassmann_distance,
    krzanowski_similarity,
    lambda_similarity,
)
from ..representation.spd import (
    affine_invariant_distance,
    bures_wasserstein_distance,
    gaussian_jeffreys_divergence,
    gaussian_w2_distance,
    log_euclidean_distance,
)
from . import _dp
from .dtw import STEP_PATTERNS, window_mask

__all__ = [
    "SegmentModel",
    "segment_models",
    "segment_local_cost",
    "segment_dtw",
    "MixedSegmentDistance",
    "CBDTW",
    "PLADistance",
    "segpca_distance",
    "LOCAL_DISTANCES",
]


@dataclass
class SegmentModel:
    """Descriptor of one segment: location, level, trend and correlation
    structure."""

    start: int
    stop: int
    mean: np.ndarray
    cov: np.ndarray
    loadings: np.ndarray
    eigenvalues: np.ndarray
    slope: np.ndarray
    intercept: np.ndarray

    @property
    def length(self) -> int:
        return self.stop - self.start


def _fit_segment(S, start, stop, p):
    m, n = S.shape
    mu = S.mean(0)
    D = S - mu
    C = D.T @ D / max(m, 1)
    lam, U = np.linalg.eigh((C + C.T) / 2)
    o = np.argsort(lam)[::-1]
    lam, U = np.clip(lam[o], 0, None), U[:, o]
    if m > 1:
        t = np.arange(m, dtype=float)
        tc = t - t.mean()
        slope = (tc @ D) / max(tc @ tc, 1e-12)
        intercept = mu - slope * t.mean()
    else:
        slope = np.zeros(n)
        intercept = mu.copy()
    return SegmentModel(start, stop, mu, C, U[:, : min(p, n)], lam, slope, intercept)


def segment_models(X, segmentation: Segmentation, n_components: int = 2, lags: int = 0) -> list[SegmentModel]:
    """Descriptors of the segments of ``X``. With ``lags`` the covariance and
    the loadings describe the lag-extended (dynamic) data of the segment,
    while the mean, slope and intercept refer to the original variables."""
    A = as_series(X)
    out = []
    for a, b in segmentation.segments:
        S = A[a:b]
        if lags and len(S) > lags + 1:
            Sd = dynamize(S, lags)
            mdl = _fit_segment(Sd, a, b, n_components)
            base = _fit_segment(S, a, b, n_components)
            mdl.mean, mdl.slope, mdl.intercept = base.mean, base.slope, base.intercept
        else:
            mdl = _fit_segment(S, a, b, n_components)
            if lags:  # too short: pad the model to the dynamic dimension
                k = A.shape[1] * (lags + 1)
                mdl.cov = np.eye(k) * 1e-6
                mdl.loadings = np.eye(k)[:, : n_components]
                mdl.eigenvalues = np.zeros(k)
        out.append(mdl)
    return out


def _angle(slope):
    return np.arctan(slope) / (np.pi / 2)


LOCAL_DISTANCES = (
    "krzanowski", "lambda", "eros", "grassmann", "chordal",
    "log_euclidean", "affine_invariant", "bures_wasserstein", "gaussian_w2", "jeffreys",
    "mean", "slope", "mpla", "spla", "mdpla",
)


def segment_local_cost(A: list[SegmentModel], B: list[SegmentModel], local="krzanowski", weights=(0.5, 0.5),
                       scale=None) -> np.ndarray:
    """Local cost matrix between two sequences of segment models.

    ``local`` is one of :data:`LOCAL_DISTANCES` or a callable
    ``f(model_a, model_b) -> float``. ``weights`` are the (mean, slope)
    weights of ``"mdpla"``; ``scale`` the level scaling of the mean-based
    measures (values are divided by it, as the representation of MDPLA is
    scaled to [-1, 1])."""
    na, nb = len(A), len(B)
    C = np.empty((na, nb))
    s = 1.0 if scale is None else float(scale)
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            if callable(local):
                d = local(a, b)
            elif local == "krzanowski":
                d = 1.0 - krzanowski_similarity(a.loadings, b.loadings)
            elif local == "lambda":
                d = 1.0 - lambda_similarity(a.loadings, a.eigenvalues, b.loadings, b.eigenvalues)
            elif local == "eros":
                _, Ua = np.linalg.eigh(a.cov)
                _, Ub = np.linalg.eigh(b.cov)
                w = (a.eigenvalues + b.eigenvalues) / max(np.sum(a.eigenvalues + b.eigenvalues), 1e-300)
                d = 1.0 - eros_similarity(Ua[:, ::-1], Ub[:, ::-1], w)
            elif local == "grassmann":
                d = grassmann_distance(a.loadings, b.loadings)
            elif local == "chordal":
                d = chordal_distance(a.loadings, b.loadings)
            elif local == "log_euclidean":
                d = log_euclidean_distance(a.cov, b.cov)
            elif local == "affine_invariant":
                d = affine_invariant_distance(a.cov, b.cov)
            elif local == "bures_wasserstein":
                d = bures_wasserstein_distance(a.cov, b.cov)
            elif local == "gaussian_w2":
                d = gaussian_w2_distance(a.mean, a.cov[: len(a.mean), : len(a.mean)], b.mean,
                                         b.cov[: len(b.mean), : len(b.mean)])
            elif local == "jeffreys":
                d = gaussian_jeffreys_divergence(a.mean, a.cov[: len(a.mean), : len(a.mean)], b.mean,
                                                 b.cov[: len(b.mean), : len(b.mean)])
            elif local in ("mean", "mpla"):
                d = float(np.mean(np.abs(a.mean - b.mean))) / s
            elif local in ("slope", "spla"):
                d = float(np.mean(np.abs(_angle(a.slope) - _angle(b.slope))))
            elif local == "mdpla":
                dm = float(np.mean(np.abs(a.mean - b.mean))) / s
                ds = float(np.mean(np.abs(_angle(a.slope) - _angle(b.slope))))
                d = weights[0] * dm + weights[1] * ds
            else:
                raise ValueError(f"unknown local distance {local!r}")
            C[i, j] = d
    return C


def segment_dtw(A: list[SegmentModel], B: list[SegmentModel], local="krzanowski", window=None,
                step: str = "symmetric1", weights=(0.5, 0.5), scale=None, return_path: bool = False,
                warping: bool = True):
    """DTW over two sequences of segment models.

    With ``warping=False`` corresponding segments are compared index by
    index (requires equal numbers of segments): the SEGPCA-type rigid
    comparison."""
    C = segment_local_cost(A, B, local, weights, scale)
    if not warping:
        if C.shape[0] != C.shape[1]:
            raise ValueError("rigid comparison needs equal numbers of segments")
        d = float(np.trace(C))
        path = np.column_stack([np.arange(len(C)), np.arange(len(C))])
        return (d, path) if return_path else d
    mask = window_mask(C.shape[0], C.shape[1], window)
    D = _dp.accumulate(np.ascontiguousarray(C), mask, STEP_PATTERNS[step], 0.0, False, False)
    d = float(D[-1, -1])
    if return_path:
        return d, _dp.backtrack(D, np.ascontiguousarray(C), STEP_PATTERNS[step], 0.0, False)
    return d


class MixedSegmentDistance:
    """Weighted multivariate segment dissimilarity (a generalization of MDPLA).

    For two segment models the components are

    * ``"level"``: mean absolute difference of the means (in units of the
      collection standard deviation);
    * ``"trend"``: mean absolute difference of the slope angles, scaled to [0, 1];
    * ``"structure"``: :math:`1-s_{PCA}` of the principal subspaces;
    * ``"scale"``: :math:`\\lvert\\log(\\operatorname{tr}\\Sigma_a/\\operatorname{tr}\\Sigma_b)\\rvert`;
    * ``"duration"``: :math:`\\lvert\\log(L_a/L_b)\\rvert`.

    ``weights`` is a dict of non-negative weights; components with zero
    weight are skipped. The weights can be learned by
    :func:`~mvtsa.warping.learning.learn_segment_weights`.

    Examples
    --------
    >>> d = MixedSegmentDistance({"level": 1.0, "trend": 1.0})
    >>> callable(d)
    True
    """

    COMPONENTS = ("level", "trend", "structure", "scale", "duration")

    def __init__(self, weights=None, level_scale: float = 1.0):
        self.weights = dict(weights or {"level": 0.5, "trend": 0.5})
        self.level_scale = level_scale
        bad = set(self.weights) - set(self.COMPONENTS)
        if bad:
            raise ValueError(f"unknown components {sorted(bad)}")

    def components(self, a: SegmentModel, b: SegmentModel) -> dict[str, float]:
        out = {}
        w = self.weights
        if w.get("level", 0):
            out["level"] = float(np.mean(np.abs(a.mean - b.mean))) / self.level_scale
        if w.get("trend", 0):
            out["trend"] = float(np.mean(np.abs(_angle(a.slope) - _angle(b.slope))))
        if w.get("structure", 0):
            out["structure"] = 1.0 - krzanowski_similarity(a.loadings, b.loadings)
        if w.get("scale", 0):
            ta, tb = max(np.trace(a.cov), 1e-12), max(np.trace(b.cov), 1e-12)
            out["scale"] = float(abs(np.log(ta / tb)))
        if w.get("duration", 0):
            out["duration"] = float(abs(np.log(max(a.length, 1) / max(b.length, 1))))
        return out

    def __call__(self, a: SegmentModel, b: SegmentModel) -> float:
        comp = self.components(a, b)
        return float(sum(self.weights[k] * v for k, v in comp.items()))

    def __repr__(self):
        return f"MixedSegmentDistance({self.weights!r})"


class _SegmentedCollection:
    """Shared machinery: segment every series of a collection once."""

    def _segment_one(self, x):
        raise NotImplementedError

    def fit(self, collection, y=None):
        C = as_collection(collection)
        all_ = np.vstack(C)
        self.loc_, self.scale_ = all_.mean(0), np.where(all_.std(0) < 1e-12, 1.0, all_.std(0))
        self.models_ = [self._segment_one(x) for x in C]
        self.n_series_ = len(C)
        return self

    def transform(self, x) -> list[SegmentModel]:
        """Segment models of a new (query) series, segmented "according to the
        database" (same settings and scaling)."""
        return self._segment_one(as_series(x))

    def _models(self, item):
        if isinstance(item, int | np.integer):
            return self.models_[int(item)]
        if isinstance(item, list) and item and isinstance(item[0], SegmentModel):
            return item
        return self.transform(item)

    def pairwise(self, X=None, Y=None, n_jobs: int | None = None) -> np.ndarray:
        """Distance matrix between the fitted collection (or ``X``) and ``Y``."""
        A = self.models_ if X is None else [self.transform(x) for x in as_collection(X)]
        B = A if Y is None else [self.transform(y) for y in as_collection(Y)]
        sym = Y is None
        D = np.zeros((len(A), len(B)))
        for i in range(len(A)):
            j0 = i + 1 if sym else 0
            for j in range(j0, len(B)):
                D[i, j] = self._dist(A[i], B[j])
                if sym:
                    D[j, i] = D[i, j]
        return D

    def distance(self, x, y) -> float:
        """Distance of two series (raw arrays, or indices into the fitted collection)."""
        return self._dist(self._models(x), self._models(y))

    def path(self, x, y):
        """Optimal segment-level warping path ``(L, 2)`` of two series."""
        A, B = self._models(x), self._models(y)
        return self._dist(A, B, return_path=True)[1]


class CBDTW(_SegmentedCollection):
    """Correlation-based dynamic time warping (Bankó and Abonyi, 2012).

    Steps (Bankó, 2015, Section 3.1): (1) every series of the database is
    segmented by the homogeneity of its correlation structure -- bottom-up
    with the PCA :math:`Q` (or :math:`T^2`) cost; (2) a query is segmented in
    the same way; (3) DTW aligns the segment sequences with the local
    dissimilarity :math:`1-s_{PCA}`.

    Parameters
    ----------
    n_segments : int or float
        Segments per series; a float in (0, 1) is a fraction of the length.
    n_components : int
        Principal components of the segment models (and of the segmentation cost).
    statistic : {"Q", "T2"}
        Segmentation cost.
    lags : int
        Dynamic PCA lags: ``lags > 0`` gives the process-dynamics-aware
        measure of thesis II.
    local : str or callable
        Local dissimilarity of the segment models: ``"krzanowski"`` (CBDTW),
        ``"lambda"``, ``"eros"``, ``"grassmann"``, ``"chordal"`` or the
        Riemannian ``"log_euclidean"``, ``"affine_invariant"``,
        ``"bures_wasserstein"``, ``"gaussian_w2"``, ``"jeffreys"``, or a
        :class:`MixedSegmentDistance`.
    window : DTW window over segment indices (see :func:`window_mask`).
    step : str
        Step pattern (Bankó used type I = ``"symmetric1"``).
    warping : bool
        ``False`` gives SEGPCA (rigid segment-wise comparison).
    standardize : bool
        Standardize all series with the statistics of the fitted collection.
    initial_size : int, optional
        Initial segment length of the bottom-up segmentation.

    Examples
    --------
    >>> from mvtsa.datasets import make_signatures
    >>> data, writer = make_signatures(n_writers=3, n_per_writer=4, random_state=0)
    >>> D = CBDTW(n_segments=8, n_components=2).fit(data).pairwise()
    >>> D.shape
    (12, 12)
    """

    def __init__(self, n_segments=10, n_components: int = 2, statistic: str = "Q", lags: int = 0,
                 local="krzanowski", window=None, step: str = "symmetric1", warping: bool = True,
                 standardize: bool = True, initial_size: int | None = None):
        self.n_segments = n_segments
        self.n_components = n_components
        self.statistic = statistic
        self.lags = lags
        self.local = local
        self.window = window
        self.step = step
        self.warping = warping
        self.standardize = standardize
        self.initial_size = initial_size

    def _segment_one(self, x):
        from ..segmentation.costs import CostPCA
        from ..segmentation.search import BottomUp

        A = (x - self.loc_) / self.scale_ if self.standardize else x
        T = A.shape[0]
        c = self.n_segments
        c = max(1, int(round(c * T))) if isinstance(c, float) and c < 1 else int(c)
        dim = A.shape[1] * (self.lags + 1)
        p = min(self.n_components, dim)
        ini = self.initial_size or max(2 * dim, 4, self.lags + 2)
        c = min(c, max(1, T // ini))
        cost = CostPCA(p, self.statistic, lags=self.lags, scale=False)
        seg = BottomUp(cost, n_segments=c, initial_size=ini).segment(A)
        return segment_models(A, seg, p, self.lags)

    def _dist(self, A, B, return_path=False):
        return segment_dtw(A, B, self.local, self.window, self.step, return_path=return_path, warping=self.warping)


def segpca_distance(x, y, n_segments: int = 10, n_components: int = 2) -> float:
    """SEGPCA baseline: equal numbers of PCA-homogeneous segments compared
    index by index with :math:`1-s_{PCA}` (no warping)."""
    m = CBDTW(n_segments, n_components, warping=False).fit([x, y])
    if len(m.models_[0]) != len(m.models_[1]):
        k = min(len(m.models_[0]), len(m.models_[1]))
        m.n_segments = k
        m.fit([x, y])
    return m.distance(0, 1)


class PLADistance(_SegmentedCollection):
    """Dissimilarities of piecewise linear approximations: MPLA, SPLA and
    the mixed MDPLA measure (Bankó and Abonyi, 2015).

    Every series is approximated by ``n_segments`` linear segments (bottom-up
    PLA). The mean of a segment is scaled to [-1, 1] by the largest absolute
    segment mean of the collection, and its trend is the angle of its slope,
    :math:`\\arctan(s)` scaled by :math:`2/\\pi`;

    * ``kind="mpla"``: :math:`d=\\lvert\\bar x_i-\\bar y_j\\rvert`;
    * ``kind="spla"``: :math:`d=\\lvert\\arctan s_i-\\arctan s_j\\rvert` (eq. 5.2);
    * ``kind="mdpla"``: :math:`d=w_M d_{MPLA}+w_S d_{SPLA}` (eq. 5.3).

    Parameters
    ----------
    n_segments : int
    kind : {"mpla", "spla", "mdpla"}
    weights : (w_M, w_S)
    warping : bool
        DTW over segments (``True``) or index-wise comparison.
    window : DTW window over segment indices.
    znormalize : bool
        z-normalize every series first (as in the UCR experiments).
    """

    def __init__(self, n_segments: int = 10, kind: str = "mdpla", weights=(0.5, 0.5), warping: bool = True,
                 window=None, znormalize: bool = True):
        self.n_segments = n_segments
        self.kind = kind
        self.weights = weights
        self.warping = warping
        self.window = window
        self.znormalize = znormalize

    def fit(self, collection, y=None):
        super().fit(collection)
        means = np.concatenate([np.abs(np.array([m.mean for m in ms])).ravel() for ms in self.models_])
        self.level_scale_ = float(means.max()) if len(means) and means.max() > 0 else 1.0
        return self

    def _segment_one(self, x):
        from ..segmentation.costs import CostLinear
        from ..segmentation.search import BottomUp

        A = as_series(x)
        if self.znormalize:
            A = (A - A.mean(0)) / np.where(A.std(0) < 1e-12, 1.0, A.std(0))
        c = min(int(self.n_segments), max(1, A.shape[0] // 2))
        seg = BottomUp(CostLinear(), n_segments=c, initial_size=2).segment(A)
        return segment_models(A, seg, 1)

    def _dist(self, A, B, return_path=False):
        return segment_dtw(A, B, self.kind, self.window, "symmetric1", weights=self.weights,
                           scale=getattr(self, "level_scale_", 1.0), return_path=return_path, warping=self.warping)

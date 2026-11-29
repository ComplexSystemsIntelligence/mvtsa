"""Latent-variable (PCA-based) segmentation of multivariate time series.

* :class:`PCASegmenter` -- bottom-up (or any other search) segmentation with
  the Hotelling :math:`T^2` and :math:`Q` costs of local PCA models
  (Abonyi, Feil, Németh and Árva, 2005; Bankó, 2015, Ch. 3);
* :class:`DPCASegmenter` -- the same on the lag-extended data matrix:
  process-dynamics-aware segmentation (Bankó, Dobos and Abonyi, 2011;
  Bankó, 2015, Ch. 4), with automatic lag selection;
* :class:`KrzanowskiSegmenter` -- off-line bottom-up merging of neighbouring
  segments by the Krzanowski similarity of their (dynamic) PCA models
  (Dobos and Abonyi, 2012);
* :class:`RecursivePCASegmenter` -- on-line detection of homogeneous
  operation ranges: a recursive (dynamic) PCA model with a variable
  forgetting factor is compared at every sample with the model of the
  current segment (Dobos and Abonyi, 2012; Dobos, 2015, thesis 1).
"""

from __future__ import annotations

import numpy as np

from .._base import BaseSegmenter, Segmentation, as_series
from ..preprocessing import dynamize
from ..representation.pca_models import (
    PCAModel,
    RecursivePCA,
    eros_similarity,
    krzanowski_similarity,
    lambda_similarity,
    resolve_n_components,
    select_dpca_lag,
)
from .costs import CostPCA
from .neighbors import NeighborMergeSegmenter
from .search import BottomUp, OptimalPartition, TopDown

__all__ = ["PCASegmenter", "DPCASegmenter", "KrzanowskiSegmenter", "RecursivePCASegmenter"]

_SEARCH = {"bottomup": BottomUp, "topdown": TopDown, "optimal": OptimalPartition}


class PCASegmenter(BaseSegmenter):
    """Segmentation by the homogeneity of local PCA models.

    Parameters
    ----------
    n_segments : int
        Number of segments (see :mod:`mvtsa.segmentation.selection` for
        choosing it from the cost curve).
    n_components : int, float or str
        Retained principal components; a float is a fraction of variance
        (90--95 % is common practice, Bankó 2015).
    statistic : {"Q", "T2", "both"}
        ``"Q"`` segments by the change of the correlation structure, ``"T2"``
        by the drift of the operating point inside the principal subspace.
    search : {"bottomup", "topdown", "optimal"}
    initial_size : int
        Initial segment length of the bottom-up search; for dynamic PCA at
        least five samples per lagged variable are used.
    aggregate : {"sum", "mean"}
        See :class:`~mvtsa.segmentation.costs.CostPCA`.
    scale : bool
        Standardize the variables first.
    lags : int
        Lags of dynamic PCA (0: static PCA).

    Attributes
    ----------
    segmentation_ : Segmentation
    tree_ : MergeTree (bottom-up search only)
    models_ : list of PCAModel
        The local PCA model of every segment.

    Examples
    --------
    >>> from mvtsa.datasets import make_correlation_switching
    >>> X, cps, _ = make_correlation_switching(n_segments=3, length=200, random_state=0)
    >>> PCASegmenter(n_segments=3, n_components=1).segment(X).change_points.tolist()
    [200, 400]
    """

    def __init__(self, n_segments: int = 2, n_components=0.95, statistic: str = "Q", search: str = "bottomup",
                 initial_size: int = 10, aggregate: str = "sum", scale: bool = True, lags: int = 0):
        self.n_segments = n_segments
        self.n_components = n_components
        self.statistic = statistic
        self.search = search
        self.initial_size = initial_size
        self.aggregate = aggregate
        self.scale = scale
        self.lags = lags

    def _cost(self):
        return CostPCA(self.n_components, self.statistic, lags=self._lags_used, aggregate=self.aggregate,
                       scale=self.scale)

    def _segment(self, X):
        self._lags_used = int(self.lags)
        cost = self._cost()
        # local models need several samples per (lagged) variable
        ini = max(int(self.initial_size), 5 * X.shape[1] * (self._lags_used + 1) if self._lags_used else 0,
                  self._lags_used + 2)
        self.initial_size_ = ini
        if self.search == "bottomup":
            s = BottomUp(cost, n_segments=self.n_segments, initial_size=ini)
        elif self.search == "topdown":
            s = TopDown(cost, n_segments=self.n_segments, jump=max(1, self.initial_size // 2))
        elif self.search == "optimal":
            s = OptimalPartition(cost, n_segments=self.n_segments, jump=max(1, self.initial_size))
        else:
            raise ValueError(f"unknown search {self.search!r}")
        seg = s.segment(X)
        self.cost_ = s.cost_
        if hasattr(s, "tree_"):
            self.tree_ = s.tree_
        self.models_ = []
        Z = X
        if self.scale:
            sd = X.std(0)
            Z = (X - X.mean(0)) / np.where(sd < 1e-12, 1.0, sd)
        for a, b in seg.segments:
            if b - a > self._lags_used + 2:
                self.models_.append(PCAModel(self.cost_.p_, lags=self._lags_used).fit(Z[a:b]))
            else:
                self.models_.append(None)
        seg.meta.update({"method": type(self).__name__, "statistic": self.statistic, "lags": self._lags_used,
                         "n_components": int(self.cost_.p_)})
        return seg


class DPCASegmenter(PCASegmenter):
    """Process-dynamics-aware segmentation with dynamic PCA.

    Every sample is extended with its ``lags`` past values (Ku, Storer and
    Georgakis, 1995) and the PCA costs are evaluated on the extended matrix,
    so that segments become homogeneous in their *dynamics*, not only in
    their static correlation (Bankó, Dobos and Abonyi, 2011).

    Parameters
    ----------
    lags : int or "auto"
        Number of lags; ``"auto"`` uses :func:`select_dpca_lag` (Ku et al.).
    max_lag : int
        Upper bound of the automatic lag selection.
    Other parameters as in :class:`PCASegmenter`.
    """

    def __init__(self, n_segments: int = 2, lags="auto", n_components=0.95, statistic: str = "Q",
                 search: str = "bottomup", initial_size: int = 10, aggregate: str = "sum", scale: bool = True,
                 max_lag: int = 5):
        super().__init__(n_segments=n_segments, n_components=n_components, statistic=statistic, search=search,
                         initial_size=initial_size, aggregate=aggregate, scale=scale, lags=0)
        self.lags = lags
        self.max_lag = max_lag

    def _segment(self, X):
        lags = select_dpca_lag(X, self.max_lag) if self.lags == "auto" else int(self.lags)
        lags = max(int(lags), 1)
        self.lags_ = lags
        saved = self.lags
        self.lags = lags
        try:
            return super()._segment(X)
        finally:
            self.lags = saved


def _pca_model(Z, p, center=True):
    mu = Z.mean(0) if center else np.zeros(Z.shape[1])
    D = Z - mu
    C = D.T @ D / max(len(Z), 1)
    lam, U = np.linalg.eigh((C + C.T) / 2)
    o = np.argsort(lam)[::-1]
    return np.clip(lam[o], 0, None), U[:, o[:p]], mu


class KrzanowskiSegmenter(NeighborMergeSegmenter):
    """Off-line bottom-up segmentation by the similarity of neighbouring
    (dynamic) PCA models.

    The series is cut into windows; adjacent segments are merged in the
    order of decreasing PCA similarity, i.e. increasing
    :math:`1-s_{PCA}` (Krzanowski, 1979), which compares the hyperplanes of
    the local models (Dobos and Abonyi, 2012).

    Parameters
    ----------
    n_segments : int, optional
    threshold : float, optional
        Stop when the dissimilarity :math:`1-s` of the most similar pair
        exceeds the threshold.
    n_components : int or float
        Components of the local models (a float is resolved on the whole series).
    lags : int
        Dynamic PCA lags.
    similarity : {"krzanowski", "lambda", "eros"}
    mean_weight : float
        Optional weight of a mean-shift term (the normalized squared distance of
        the segment means) added to the subspace dissimilarity, so that
        operating ranges that differ only in their level are also separated.
    initial_size : int
    """

    def __init__(self, n_segments: int | None = None, threshold: float | None = None, n_components=2,
                 lags: int = 0, similarity: str = "krzanowski", mean_weight: float = 0.0, initial_size: int = 30,
                 scale: bool = True):
        super().__init__(self._diss, n_segments=n_segments, threshold=threshold, initial_size=initial_size,
                         name="KrzanowskiSegmenter")
        self.n_components = n_components
        self.lags = lags
        self.similarity = similarity
        self.mean_weight = mean_weight
        self.scale = scale

    def get_params(self, deep=True):
        p = super().get_params(deep)
        p.pop("dissimilarity", None)
        p.pop("name", None)
        return p

    def _diss(self, Z, left, right):
        a, b = left
        _, c = right
        ra, rb, rc = (max(v - self._L, 0) for v in (a, b, c))
        A, B = self._Z[ra:rb], self._Z[rb:rc]
        if len(A) < 2 or len(B) < 2:
            return 0.0
        la, Ua, ma = _pca_model(A, self._p)
        lb, Ub, mb = _pca_model(B, self._p)
        if self.similarity == "krzanowski":
            s = krzanowski_similarity(Ua, Ub)
        elif self.similarity == "lambda":
            s = lambda_similarity(Ua, la, Ub, lb)
        elif self.similarity == "eros":
            _, Ua_all, _ = _pca_model(A, A.shape[1])
            _, Ub_all, _ = _pca_model(B, B.shape[1])
            s = eros_similarity(Ua_all, Ub_all)
        else:
            raise ValueError(f"unknown similarity {self.similarity!r}")
        d = 1.0 - s
        if self.mean_weight:
            d += self.mean_weight * float(np.sum((ma - mb) ** 2)) / A.shape[1]
        return d

    def _segment(self, X):
        Z = X
        if self.scale:
            sd = X.std(0)
            Z = (X - X.mean(0)) / np.where(sd < 1e-12, 1.0, sd)
        self._L = int(self.lags)
        if self._L:
            Z = dynamize(Z, self._L)
        self._Z = Z
        lam = np.clip(np.linalg.eigvalsh(np.cov(Z.T).reshape(Z.shape[1], Z.shape[1]))[::-1], 0, None)
        self._p = resolve_n_components(lam, self.n_components)
        self.dissimilarity = self._diss
        seg = super()._segment(X)
        seg.meta.update({"lags": self._L, "n_components": int(self._p)})
        return seg


class RecursivePCASegmenter(BaseSegmenter):
    """On-line segmentation with recursive (dynamic) PCA.

    A recursive PCA model with a variable forgetting factor is updated at
    every sample (:class:`~mvtsa.representation.pca_models.RecursivePCA`).
    The model of the current segment is frozen after ``warmup`` samples;
    when the Krzanowski similarity between the running model and the
    segment model stays below ``threshold`` for ``patience`` consecutive
    samples, a change point is declared at the first of them and a new
    segment starts (Dobos and Abonyi, 2012). The detector works sample by
    sample, so it can be run on a stream with :meth:`partial_fit`.

    Parameters
    ----------
    threshold : float
        Similarity limit in [0, 1].
    n_components : int
        Components compared.
    forgetting : float
        Nominal forgetting factor of the recursive model.
    variable_forgetting : bool
        Use the Fortescue-type variable forgetting factor.
    lags : int
        Dynamic PCA lags.
    warmup : int
        Samples used to build the model of a new segment.
    patience : int
        Consecutive low-similarity samples required for a change.
    scale : bool or (mean, std)
        Standardization; ``True`` uses the statistics of the series passed to
        :meth:`fit`, a tuple fixes them for streaming use.
    refine : bool
        After a detection, localize the change retrospectively: the split of
        the samples of the current segment that minimizes the two-segment PCA
        :math:`Q` + :math:`T^2` (Gaussian) cost; the detection delay of the
        recursive model is removed from the reported change point.

    Attributes
    ----------
    similarity_ : array (T,)
        Similarity profile (NaN during warm-up).
    forgetting_ : array (T,)
        Forgetting factor used at every sample.
    """

    def __init__(self, threshold: float = 0.8, n_components: int = 2, forgetting: float = 0.98,
                 variable_forgetting: bool = True, lags: int = 0, warmup: int = 50, patience: int = 5, scale=True,
                 refine: bool = True):
        self.refine = refine
        self.threshold = threshold
        self.n_components = n_components
        self.forgetting = forgetting
        self.variable_forgetting = variable_forgetting
        self.lags = lags
        self.warmup = warmup
        self.patience = patience
        self.scale = scale

    # -- streaming interface ------------------------------------------------
    def reset(self, mean=None, std=None):
        self._mean = mean
        self._std = std
        self._t = 0
        self._seg_start = 0
        self._rpca = RecursivePCA(self.forgetting, variable=self.variable_forgetting, n_components=self.n_components,
                                  lags=self.lags)
        self._ref = None
        self._buffer = []
        self._low = 0
        self._low_start = None
        self.change_points_ = []
        self._sim, self._lam = [], []
        return self

    def partial_fit(self, x) -> bool:
        """Process one sample; returns ``True`` if a change point was declared."""
        if not hasattr(self, "_t"):
            self.reset()
        x = np.asarray(x, float).ravel()
        if self._mean is not None:
            x = (x - self._mean) / self._std
        changed = False
        t = self._t
        self._buffer.append(x)
        if self._ref is None:
            lam = self._rpca.update(x)
            self._sim.append(np.nan)
            self._lam.append(lam)
            if t - self._seg_start + 1 >= self.warmup:
                block = np.array(self._buffer[-self.warmup:])
                Z = dynamize(block, self.lags) if self.lags else block
                lam_e, U, _ = _pca_model(Z, self.n_components)
                self._ref = U
                self._rpca.initialize(block)
        else:
            lam = self._rpca.update(x)
            _, U = self._rpca.model()
            s = krzanowski_similarity(self._ref, U[:, : self._ref.shape[1]])
            self._sim.append(s)
            self._lam.append(lam)
            if s < self.threshold:
                if self._low == 0:
                    self._low_start = t
                self._low += 1
                if self._low >= self.patience:
                    cp = self._low_start
                    keep = 1
                    if self.refine:
                        cp, keep = self._localize(t)
                    self.change_points_.append(cp)
                    changed = True
                    self._buffer = self._buffer[-keep:]
                    self._seg_start = t + 1 - len(self._buffer)
                    self._ref = None
                    self._rpca = RecursivePCA(self.forgetting, variable=self.variable_forgetting,
                                              n_components=self.n_components, lags=self.lags)
                    for z in self._buffer:
                        self._rpca.update(z)
                    self._low = 0
                    if len(self._buffer) >= self.warmup:
                        block = np.array(self._buffer[-self.warmup:])
                        Z = dynamize(block, self.lags) if self.lags else block
                        _, U, _ = _pca_model(Z, self.n_components)
                        self._ref = U
                        self._rpca.initialize(block)
            else:
                self._low = 0
        self._t += 1
        return changed

    def _localize(self, t):
        """Best split of the current segment's samples (two Gaussian pieces);
        returns the global change point and the number of buffered samples
        that belong to the new segment."""
        from .costs import CostNormal

        B = np.array(self._buffer)
        m = len(B)
        ms = max(5, B.shape[1] + 2)
        if m < 2 * ms + 1:
            return self._low_start, 1
        c = CostNormal().fit(B)
        best, arg = np.inf, None
        for k in range(ms, m - ms + 1):
            v = c.error(0, k) + c.error(k, m)
            if v < best:
                best, arg = v, k
        start = t + 1 - m
        return int(start + arg), int(m - arg)

    def _segment(self, X):
        if self.scale is True:
            sd = X.std(0)
            self.reset(X.mean(0), np.where(sd < 1e-12, 1.0, sd))
        elif isinstance(self.scale, tuple):
            self.reset(*self.scale)
        else:
            self.reset()
        for x in X:
            self.partial_fit(x)
        self.similarity_ = np.array(self._sim)
        self.forgetting_ = np.array(self._lam)
        T = X.shape[0]
        cps = [c for c in self.change_points_ if 0 < c < T]
        return Segmentation(cps, T, meta={"method": "RecursivePCASegmenter", "lags": self.lags})


def pca_segment_models(X, segmentation, n_components=0.95, lags: int = 0, scale: bool = True) -> list[PCAModel]:
    """Fit a (dynamic) PCA model to every segment of a segmentation."""
    A = as_series(X)
    if scale:
        sd = A.std(0)
        A = (A - A.mean(0)) / np.where(sd < 1e-12, 1.0, sd)
    return [PCAModel(n_components, lags=lags).fit(A[a:b]) for a, b in segmentation.segments]

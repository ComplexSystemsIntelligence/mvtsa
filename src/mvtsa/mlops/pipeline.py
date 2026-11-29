"""Analysis pipelines: from raw series to segments, regimes and decisions.

:class:`AnalysisPipeline` chains the typical steps of an industrial time
series analysis -- standardization fitted on reference data, segmentation,
regime (state) learning over the segments of one or many series -- into one
object that can be fitted, applied to new data, serialized, versioned and
monitored. It is the unit that the MLOps tools of :mod:`mvtsa.mlops` work
with.
"""

from __future__ import annotations

import numpy as np

from .._base import Segmentation, as_collection, as_series

__all__ = ["AnalysisPipeline"]


class AnalysisPipeline:
    """Preprocess -> segment -> learn regimes -> label new data.

    Parameters
    ----------
    segmenter : segmenter object
        Applied to every (standardized) series.
    n_regimes : int, optional
        Number of regimes learned by clustering the segment models of the
        training data; ``None`` skips regime learning.
    standardize : {"zscore", "robust", "minmax", None}
    descriptor, metric : segment model and distance used for the regimes
        (see :func:`~mvtsa.segmentation.segment_descriptors`).
    min_regime_length : int
        Segments shorter than this are not used to learn the regimes.

    Attributes
    ----------
    scaler_ : Standardizer
    regime_models_ : list of (mean, covariance)
        Gaussian model of every regime.
    training_segmentations_ : list of Segmentation

    Examples
    --------
    >>> from mvtsa.datasets import make_regime_process
    >>> from mvtsa.segmentation import BottomUp
    >>> X, cps, states = make_regime_process(3, 6, 120, random_state=0)
    >>> pipe = AnalysisPipeline(BottomUp("normal", n_segments=6, initial_size=12), n_regimes=3).fit(X)
    >>> pipe.predict(X).n_segments >= 1
    True
    """

    def __init__(self, segmenter=None, n_regimes: int | None = None, standardize: str | None = "zscore",
                 descriptor: str = "gaussian", metric: str = "gaussian_w2", min_regime_length: int = 10):
        self.segmenter = segmenter
        self.n_regimes = n_regimes
        self.standardize = standardize
        self.descriptor = descriptor
        self.metric = metric
        self.min_regime_length = min_regime_length

    def get_params(self, deep=True):
        return {k: getattr(self, k) for k in ("segmenter", "n_regimes", "standardize", "descriptor", "metric",
                                              "min_regime_length")}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def _seg(self):
        from ..segmentation import BottomUp

        return self.segmenter if self.segmenter is not None else BottomUp("normal", n_segments=10, initial_size=15)

    def _scale(self, x):
        return x if self.scaler_ is None else self.scaler_.transform(x)

    def fit(self, X, y=None):
        from ..preprocessing import Standardizer

        single = isinstance(X, np.ndarray) and X.ndim <= 2
        C = [as_series(X)] if single else as_collection(X)
        self.scaler_ = Standardizer(self.standardize).fit(C) if self.standardize else None
        self.n_features_in_ = C[0].shape[1]
        segs = [self._seg().segment(self._scale(x)) for x in C]
        self.training_segmentations_ = segs
        if self.n_regimes:
            self._learn_regimes(C, segs)
        self.fitted_ = True
        return self

    def _learn_regimes(self, C, segs):
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        from ..segmentation.states import segment_descriptors, segment_distance_matrix

        desc, where = [], []
        for k, (x, s) in enumerate(zip(C, segs, strict=True)):
            d = segment_descriptors(self._scale(x), s, self.descriptor, scale=False)
            for i, (a, b) in enumerate(s.segments):
                if b - a >= self.min_regime_length:
                    desc.append(d[i])
                    where.append((k, i))
        if len(desc) < 2:
            raise ValueError("not enough segments to learn regimes")
        D = segment_distance_matrix(desc, self.metric)
        lab = fcluster(linkage(squareform(D, checks=False), "average"), t=self.n_regimes, criterion="maxclust") - 1
        models = []
        for r in np.unique(lab):
            parts = [self._scale(C[k])[slice(*segs[k].segments[i])] for (k, i), lr in zip(where, lab, strict=True)
                     if lr == r]
            Z = np.vstack(parts)
            models.append((Z.mean(0), np.cov(Z.T).reshape(Z.shape[1], Z.shape[1]) + 1e-6 * np.eye(Z.shape[1])))
        self.regime_models_ = models
        self.n_regimes_ = len(models)

    def regime_of(self, S) -> int:
        """Regime whose Gaussian model is nearest (2-Wasserstein) to a segment."""
        from ..representation.spd import gaussian_w2_distance

        S = as_series(S)
        mu = S.mean(0)
        C = np.cov(S.T).reshape(S.shape[1], S.shape[1]) if len(S) > 1 else np.eye(S.shape[1]) * 1e-6
        d = [gaussian_w2_distance(mu, C, m, c) for m, c in self.regime_models_]
        return int(np.argmin(d))

    def predict(self, X) -> Segmentation:
        """Segment a new series and (if regimes were learned) label its segments."""
        if not getattr(self, "fitted_", False):
            raise RuntimeError("call fit first")
        Z = self._scale(as_series(X))
        seg = self._seg().segment(Z)
        if getattr(self, "regime_models_", None):
            labels = [self.regime_of(Z[a:b]) for a, b in seg.segments]
            seg = seg.with_labels(labels)
            merged = Segmentation.from_labels(seg.to_labels(states=True), meta=dict(seg.meta))
            starts = np.r_[0, merged.change_points]
            merged.labels = seg.to_labels(states=True)[starts]
            seg = merged
        return seg

    def fit_predict(self, X, y=None):
        return self.fit(X).predict(X).to_labels(states=self.n_regimes is not None)

    def score_samples(self, X) -> np.ndarray:
        """Per-sample negative log-likelihood under the best regime model
        (large values: data unlike any learned regime)."""
        Z = self._scale(as_series(X))
        ll = []
        for m, c in self.regime_models_:
            d = Z - m
            sol = np.linalg.solve(c, d.T).T
            ll.append(0.5 * (np.einsum("ij,ij->i", d, sol) + np.linalg.slogdet(c)[1]))
        return np.min(np.array(ll), axis=0)

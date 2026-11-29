"""Learning the parameters of elastic measures from labelled collections.

Bankó (2015) closed his thesis with the need for a framework that
identifies the parameters of a similarity measure -- and selects the
measure or a combination of measures -- automatically. The functions below
do this by leave-one-out one-nearest-neighbour (LOO 1-NN) accuracy, the
standard criterion of the time series classification literature
(Ratanamahatana and Keogh, 2004; Lines and Bagnall, 2015):

* :func:`learn_window` -- the Sakoe--Chiba band width of DTW;
* :func:`learn_segment_weights` -- the weights of MDPLA or of a
  :class:`~mvtsa.warping.MixedSegmentDistance`;
* :class:`ElasticEnsemble` -- a 1-NN ensemble of several elastic measures
  weighted by their LOO accuracy (Lines and Bagnall, 2015).
"""

from __future__ import annotations

import itertools

import numpy as np

from .._base import as_collection
from ..distances import get_distance, pairwise_distances

__all__ = ["loo_1nn_accuracy", "learn_window", "learn_segment_weights", "ElasticEnsemble"]


def loo_1nn_accuracy(D, labels) -> float:
    """Leave-one-out 1-NN accuracy from a distance matrix."""
    D = np.asarray(D, float).copy()
    np.fill_diagonal(D, np.inf)
    y = np.asarray(labels)
    return float(np.mean(y[np.argmin(D, axis=1)] == y))


def learn_window(collection, labels, candidates=(0.0, 0.02, 0.05, 0.1, 0.2, None), metric: str = "dtw", **kwargs):
    """Band width maximizing the LOO 1-NN accuracy (ties: the narrowest).

    Returns ``(best_window, {window: accuracy})``; ``None`` means no band."""
    C = as_collection(collection)
    scores = {}
    for w in candidates:
        if w is not None and w == 0:
            from ..preprocessing import resample_collection

            R = resample_collection(C)
            D = pairwise_distances(list(R), metric="euclidean")
        else:
            D = pairwise_distances(C, metric=metric, window=w, **kwargs)
        scores[w] = loo_1nn_accuracy(D, labels)
    best = max(scores.values())
    for w in candidates:
        if scores[w] == best:
            return w, scores
    return None, scores  # pragma: no cover


def learn_segment_weights(model, collection, labels, grid=None):
    """Grid search of the weights of a segment-level measure.

    ``model`` is a :class:`~mvtsa.warping.PLADistance` (weights ``(w_M, w_S)``)
    or a :class:`~mvtsa.warping.CBDTW` whose ``local`` is a
    :class:`~mvtsa.warping.MixedSegmentDistance`. Weights are searched on a
    simplex grid; returns ``(best_weights, {weights: accuracy})``. The
    segmentations are computed once."""
    from .segment_dtw import MixedSegmentDistance, PLADistance

    model.fit(collection)
    if isinstance(model, PLADistance):
        grid = grid or [(w, 1 - w) for w in np.linspace(0, 1, 11)]
        scores = {}
        for w in grid:
            model.weights = tuple(float(v) for v in w)
            scores[tuple(model.weights)] = loo_1nn_accuracy(model.pairwise(), labels)
        best = max(scores, key=scores.get)
        model.weights = best
        return best, scores
    if isinstance(getattr(model, "local", None), MixedSegmentDistance):
        comps = list(model.local.weights)
        levels = np.linspace(0, 1, 5)
        grid = grid or [w for w in itertools.product(levels, repeat=len(comps)) if 0.99 < sum(w) < 1.01]
        scores = {}
        for w in grid:
            model.local = MixedSegmentDistance(dict(zip(comps, w, strict=True)), model.local.level_scale)
            scores[tuple(w)] = loo_1nn_accuracy(model.pairwise(), labels)
        best = max(scores, key=scores.get)
        model.local = MixedSegmentDistance(dict(zip(comps, best, strict=True)), model.local.level_scale)
        return dict(zip(comps, best, strict=True)), scores
    raise TypeError("model must be a PLADistance or a CBDTW with a MixedSegmentDistance")


class ElasticEnsemble:
    """1-NN ensemble of elastic distances (after Lines and Bagnall, 2015).

    Each member measure votes for the label of its nearest neighbour with a
    weight equal to its LOO accuracy on the training collection.

    Parameters
    ----------
    metrics : list of names or (name, kwargs) pairs
    """

    def __init__(self, metrics=("euclidean", "dtw", "ddtw", "wdtw", "lcss", "erp", "msm", "twed")):
        self.metrics = metrics

    def _spec(self, m):
        return (m, {}) if isinstance(m, str) else (m[0], dict(m[1]))

    def fit(self, collection, labels):
        from ..preprocessing import resample_collection

        self.train_ = as_collection(collection)
        self.y_ = np.asarray(labels)
        self.weights_ = {}
        self._equal = list(resample_collection(self.train_))
        for m in self.metrics:
            name, kw = self._spec(m)
            data = self._equal if name in ("euclidean", "manhattan", "correlation", "cosine") else self.train_
            D = pairwise_distances(data, metric=name, **kw)
            self.weights_[name] = loo_1nn_accuracy(D, self.y_)
        return self

    def predict(self, collection) -> np.ndarray:
        from ..preprocessing import resample

        Q = as_collection(collection)
        classes = np.unique(self.y_)
        votes = np.zeros((len(Q), len(classes)))
        L = len(self._equal[0])
        for m in self.metrics:
            name, kw = self._spec(m)
            lock = name in ("euclidean", "manhattan", "correlation", "cosine")
            f = get_distance(name)
            train = self._equal if lock else self.train_
            for i, q in enumerate(Q):
                qq = resample(q, L) if lock else q
                d = [f(qq, t, **kw) for t in train]
                lab = self.y_[int(np.argmin(d))]
                votes[i, np.searchsorted(classes, lab)] += self.weights_[name]
        return classes[np.argmax(votes, axis=1)]

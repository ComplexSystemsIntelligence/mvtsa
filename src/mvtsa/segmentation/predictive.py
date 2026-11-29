"""Model-agnostic predictive homogeneity of adjacent segments.

Two adjacent segments are homogeneous if a learning machine cannot tell
them apart, or if a model learned on one predicts the other as well as it
predicts itself. Both criteria work with any scikit-learn compatible
estimator and plug into similarity-driven bottom-up merging
(:class:`~mvtsa.segmentation.neighbors.NeighborMergeSegmenter`):

* :class:`ClassifierHomogeneity` -- a classifier two-sample test (Lopez-Paz
  and Oquab, 2017): the cross-validated balanced accuracy of separating the
  samples of the two segments, rescaled so that 0 means indistinguishable;
  the batch counterpart of the self-supervised classification idea of ClaSP;
* :class:`RegressionHomogeneity` -- cross-prediction: the loss of a
  regression model fitted on one segment and applied to the other, relative
  to its cross-validated loss on its own segment; either for chosen targets
  from chosen inputs, or for every variable from all the others.
"""

from __future__ import annotations

import numpy as np

from .._base import check_random_state
from .neighbors import NeighborMergeSegmenter

__all__ = ["ClassifierHomogeneity", "RegressionHomogeneity", "PredictiveSegmenter"]


def _subsample(A, n, rng):
    if len(A) <= n:
        return A
    idx = np.sort(rng.choice(len(A), n, replace=False))
    return A[idx]


class ClassifierHomogeneity:
    """Dissimilarity of two segments by a classifier two-sample test.

    Parameters
    ----------
    estimator : classifier, optional
        Any scikit-learn classifier (default: 5-nearest neighbours).
    cv : int
        Folds of the stratified cross-validation.
    window : int
        If larger than 1, short stacked windows are classified instead of
        single samples (captures dynamics).
    max_samples : int
        Samples drawn from each segment.
    """

    def __init__(self, estimator=None, cv: int = 3, window: int = 1, max_samples: int = 200, random_state=0):
        self.estimator = estimator
        self.cv = cv
        self.window = window
        self.max_samples = max_samples
        self.random_state = random_state

    def _features(self, S):
        w = int(self.window)
        if w <= 1 or len(S) < w:
            return S
        return np.hstack([S[k: len(S) - w + 1 + k] for k in range(w)])

    def __call__(self, X, left, right) -> float:
        from sklearn.base import clone
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.neighbors import KNeighborsClassifier

        rng = check_random_state(self.random_state)
        A = _subsample(self._features(X[left[0]:left[1]]), self.max_samples, rng)
        B = _subsample(self._features(X[right[0]:right[1]]), self.max_samples, rng)
        if min(len(A), len(B)) < self.cv:
            return 0.0
        Z = np.vstack([A, B])
        y = np.r_[np.zeros(len(A)), np.ones(len(B))]
        est = clone(self.estimator) if self.estimator is not None else KNeighborsClassifier(5)
        cv = StratifiedKFold(self.cv, shuffle=True, random_state=int(rng.integers(2**31 - 1)))
        acc = cross_val_score(est, Z, y, cv=cv, scoring="balanced_accuracy").mean()
        return float(max(0.0, 2.0 * (acc - 0.5)))


class RegressionHomogeneity:
    """Dissimilarity of two segments by cross-prediction.

    Parameters
    ----------
    estimator : regressor, optional
        Any scikit-learn regressor (default: ordinary least squares).
    mode : {"all_from_others", "targeted"}
        Predict every variable from the others, or ``targets`` from
        ``inputs``.
    targets, inputs : sequences of column indices (``mode="targeted"``)
    cv : int
        Folds of the within-segment cross-validation.

    The dissimilarity is :math:`\\max\\bigl(0,\\log(e_{cross}/e_{within})\\bigr)`
    with mean squared errors averaged over both directions and all targets.
    """

    def __init__(self, estimator=None, mode: str = "all_from_others", targets=None, inputs=None, cv: int = 3,
                 max_samples: int = 300, random_state=0):
        self.estimator = estimator
        self.mode = mode
        self.targets = targets
        self.inputs = inputs
        self.cv = cv
        self.max_samples = max_samples
        self.random_state = random_state

    def _tasks(self, n):
        if self.mode == "targeted":
            tg = list(np.atleast_1d(self.targets if self.targets is not None else [0]))
            inp = [j for j in range(n) if j not in tg] if self.inputs is None else list(np.atleast_1d(self.inputs))
            return [(tg, inp)]
        return [([j], [i for i in range(n) if i != j]) for j in range(n)]

    def __call__(self, X, left, right) -> float:
        from sklearn.base import clone
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import KFold, cross_val_predict

        rng = check_random_state(self.random_state)
        A = _subsample(X[left[0]:left[1]], self.max_samples, rng)
        B = _subsample(X[right[0]:right[1]], self.max_samples, rng)
        if min(len(A), len(B)) < max(self.cv, 3) or X.shape[1] < 2:
            return 0.0
        base = self.estimator if self.estimator is not None else LinearRegression()
        e_cross, e_within = 0.0, 0.0
        for tg, inp in self._tasks(X.shape[1]):
            for P, Q in ((A, B), (B, A)):
                m = clone(base).fit(P[:, inp], P[:, tg].ravel() if len(tg) == 1 else P[:, tg])
                pred = m.predict(Q[:, inp]).reshape(len(Q), -1)
                e_cross += float(np.mean((Q[:, tg] - pred) ** 2))
                cvp = cross_val_predict(clone(base), P[:, inp], P[:, tg].ravel() if len(tg) == 1 else P[:, tg],
                                        cv=KFold(self.cv, shuffle=True, random_state=0)).reshape(len(P), -1)
                e_within += float(np.mean((P[:, tg] - cvp) ** 2))
        return float(max(0.0, np.log((e_cross + 1e-12) / (e_within + 1e-12))))


class PredictiveSegmenter(NeighborMergeSegmenter):
    """Bottom-up segmentation by predictive homogeneity.

    Parameters
    ----------
    kind : {"classifier", "regression"}
    estimator : scikit-learn estimator, optional
    n_segments : int, optional
    threshold : float, optional
        Stop merging when the smallest dissimilarity exceeds it.
    initial_size : int
    criterion_params : dict, optional
        Further arguments of :class:`ClassifierHomogeneity` or
        :class:`RegressionHomogeneity`.

    Examples
    --------
    >>> from mvtsa.datasets import make_piecewise_stationary
    >>> X, cps, _ = make_piecewise_stationary(3, 120, 2, random_state=0)
    >>> PredictiveSegmenter(n_segments=3, initial_size=40).segment(X).change_points.tolist()
    [120, 240]
    """

    def __init__(self, kind: str = "classifier", estimator=None, n_segments: int | None = None,
                 threshold: float | None = None, initial_size: int = 30, criterion_params: dict | None = None):
        self.kind = kind
        self.estimator = estimator
        self.criterion_params = criterion_params
        crit = self._make()
        super().__init__(crit, n_segments=n_segments, threshold=threshold, initial_size=initial_size,
                         name="PredictiveSegmenter")

    def _make(self):
        kw = dict(self.criterion_params or {})
        if self.kind == "classifier":
            return ClassifierHomogeneity(self.estimator, **kw)
        if self.kind == "regression":
            return RegressionHomogeneity(self.estimator, **kw)
        raise ValueError("kind must be 'classifier' or 'regression'")

    def _segment(self, X):
        self.dissimilarity = self._make()
        return super()._segment(X)

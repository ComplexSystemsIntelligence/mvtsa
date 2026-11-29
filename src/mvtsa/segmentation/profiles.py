"""Self-supervised profile-based segmentation.

* :class:`ClaSPSegmenter` -- the classification score profile of Ermshaus,
  Schäfer and Leser (2023): for every candidate split the subsequences to
  its left are labelled 0 and those to its right 1, and a k-nearest-neighbour
  classifier is cross-validated; a high score means that the two sides look
  different. The split with the highest score is accepted if the score is
  high enough, and the halves are segmented recursively. The profile of all
  splits is computed in :math:`O(N\\log N)` from one kNN profile, by
  counting for every subsequence the largest split at which the majority of
  its neighbours lies to the right.
* :class:`FLUSSSegmenter` -- fast low-cost unipotent semantic segmentation
  (Gharghabi et al., 2017): the corrected arc curve of the matrix profile
  index dips where few nearest-neighbour arcs cross a position, i.e. at
  regime changes.
"""

from __future__ import annotations

import numpy as np

from .._base import BaseSegmenter, Segmentation
from ..representation.matrix_profile import auto_window, knn_profile, matrix_profile

__all__ = ["clasp_profile", "ClaSPSegmenter", "arc_curve", "FLUSSSegmenter"]


def clasp_profile(X, width: int, k: int = 3, exclusion: int | None = None, score: str = "macro_f1",
                  knn=None, normalize: bool = True) -> np.ndarray:
    """Classification score profile of one series (or of ``X`` restricted to a
    range): entry ``i`` scores the split before subsequence ``i``.

    Parameters
    ----------
    width : int
        Subsequence width.
    k : int
        Neighbours of the kNN classifier (odd).
    exclusion : int, optional
        Splits closer than ``exclusion`` subsequences to the ends get score 0
        (default ``5 * width``, at most a quarter of the profile).
    score : {"macro_f1", "accuracy"}
    """
    idx = knn_profile(X, width, k, normalize=normalize)[0] if knn is None else knn
    N = len(idx)
    need = k // 2 + 1  # majority
    # m_j: largest split i such that >= need neighbours have index >= i
    srt = np.sort(idx, axis=1)
    m = srt[:, k - need]
    j = np.arange(N)
    # counts by threshold: number of j with value >= i, for i = 0..N
    def count_ge(v):
        h = np.bincount(np.clip(v, 0, N), minlength=N + 1)
        return np.cumsum(h[::-1])[::-1]

    A = count_ge(m)                    # predicted positive
    TP = count_ge(np.minimum(j, m))    # truly positive and predicted positive
    i = np.arange(N + 1)
    P = N - i
    FP = A - TP
    FN = P - TP
    TN = i - FP
    with np.errstate(divide="ignore", invalid="ignore"):
        if score == "accuracy":
            prof = (TP + TN) / N
        else:
            f1p = np.where(2 * TP + FP + FN > 0, 2 * TP / (2 * TP + FP + FN), 0.0)
            f1n = np.where(2 * TN + FN + FP > 0, 2 * TN / (2 * TN + FN + FP), 0.0)
            prof = (f1p + f1n) / 2
    prof = prof[:N]
    excl = 5 * width if exclusion is None else exclusion
    excl = min(excl, N // 4)
    prof[: max(excl, 1)] = 0.0
    prof[N - excl:] = 0.0
    return np.nan_to_num(prof)


class ClaSPSegmenter(BaseSegmenter):
    """Recursive segmentation by classification score profiles.

    Parameters
    ----------
    width : int or "auto"
        Subsequence width (``"auto"``: first autocorrelation peak).
    n_segments : int, optional
        Maximal number of segments; otherwise splitting stops when no split
        reaches ``threshold``.
    k : int
        Neighbours of the kNN classifier.
    threshold : float
        Minimal classification score of an accepted split.
    min_size : int, optional
        Minimal segment length (default ``5 * width``).
    normalize : bool
        z-normalize the subsequences (shape-based, as in ClaSP); ``False``
        also separates segments that differ only in level or amplitude.
    center : bool
        The profile scores splits between *subsequences*; with ``center`` the
        reported change point (and :attr:`profile_`) is moved by half a width,
        to the centre of the subsequences adjacent to the split, which removes
        a systematic bias of ``width/2`` samples.

    Attributes
    ----------
    profile_ : array (T,)
        Classification score profile of the whole series (first level).
    width_ : int
    """

    def __init__(self, width="auto", n_segments: int | None = None, k: int = 3, threshold: float = 0.75,
                 min_size: int | None = None, normalize: bool = True, center: bool = True):
        self.center = center
        self.width = width
        self.n_segments = n_segments
        self.k = k
        self.threshold = threshold
        self.min_size = min_size
        self.normalize = normalize

    def _segment(self, X):
        T = X.shape[0]
        w = auto_window(X) if self.width == "auto" else int(self.width)
        self.width_ = w
        ms = self.min_size or 5 * w
        prof0 = clasp_profile(X, w, self.k, exclusion=ms, normalize=self.normalize)
        off = w // 2 if self.center else 0
        self.profile_ = np.r_[np.zeros(off), prof0, np.zeros(T - len(prof0) - off)]
        cands = []  # (score, start, stop, split)

        def best(a, b, prof=None):
            if b - a < 2 * ms or b - a - w + 1 <= 2 * self.k + 1:
                return None
            p = clasp_profile(X[a:b], w, self.k, exclusion=ms, normalize=self.normalize) if prof is None else prof
            i = int(np.argmax(p))
            if p[i] < self.threshold:
                return None
            return float(p[i]), a, b, a + i

        first = best(0, T, prof0)
        if first:
            cands.append(first)
        cps, scores = [], []
        while cands:
            if self.n_segments is not None and len(cps) + 1 >= self.n_segments:
                break
            cands.sort(reverse=True)
            sc, a, b, t = cands.pop(0)
            if t - a < ms or b - t < ms:
                continue
            cps.append(t)
            scores.append(sc)
            for part in ((a, t), (t, b)):
                r = best(*part)
                if r:
                    cands.append(r)
        o = np.argsort(cps)
        cps = np.minimum(np.array(cps, int)[o] + off, T - 1)
        return Segmentation(cps, T, scores=np.array(scores)[o] if scores else None,
                            meta={"method": "ClaSPSegmenter", "width": w})


def arc_curve(mp_index: np.ndarray, width: int, exclusion_factor: int = 5) -> np.ndarray:
    """Corrected arc curve (CAC) of FLUSS from a matrix profile index."""
    N = len(mp_index)
    marks = np.zeros(N + 1)
    for i, j in enumerate(mp_index):
        lo, hi = min(i, j), max(i, j)
        marks[lo] += 1
        marks[hi] -= 1
    cross = np.cumsum(marks)[:N]
    i = np.arange(N)
    iac = 2.0 * i * (N - i) / N
    with np.errstate(divide="ignore", invalid="ignore"):
        cac = np.minimum(np.where(iac > 0, cross / iac, 1.0), 1.0)
    excl = exclusion_factor * width
    cac[:excl] = 1.0
    cac[N - excl:] = 1.0
    return cac


class FLUSSSegmenter(BaseSegmenter):
    """Regime extraction with the corrected arc curve (FLUSS).

    Parameters
    ----------
    width : int or "auto"
    n_segments : int
        Number of regimes to extract.
    exclusion_factor : int
        Exclusion zone (in widths) around chosen minima and at the edges.
    normalize : bool
        z-normalized (default) or plain Euclidean matrix profile.
    center : bool
        Move the change points and :attr:`cac_` by half a width (see
        :class:`ClaSPSegmenter`).

    Attributes
    ----------
    cac_ : array (T,)
        Corrected arc curve (low values = likely regime change).
    """

    def __init__(self, width="auto", n_segments: int = 2, exclusion_factor: int = 5, normalize: bool = True,
                 center: bool = True):
        self.center = center
        self.width = width
        self.n_segments = n_segments
        self.exclusion_factor = exclusion_factor
        self.normalize = normalize

    def _segment(self, X):
        T = X.shape[0]
        w = auto_window(X) if self.width == "auto" else int(self.width)
        self.width_ = w
        _, idx = matrix_profile(X, w, normalize=self.normalize)
        cac = arc_curve(idx, w, self.exclusion_factor)
        off = w // 2 if self.center else 0
        self.cac_ = np.r_[np.ones(off), cac, np.ones(T - len(cac) - off)]
        c = cac.copy()
        cps, scores = [], []
        ex = self.exclusion_factor * w
        for _ in range(int(self.n_segments) - 1):
            i = int(np.argmin(c))
            if c[i] >= 1.0:
                break
            cps.append(i)
            scores.append(1.0 - float(cac[i]))
            c[max(0, i - ex): i + ex] = 1.0
        o = np.argsort(cps)
        cps = np.minimum(np.array(cps, int)[o] + off, T - 1)
        return Segmentation(cps, T, scores=np.array(scores)[o] if scores else None,
                            meta={"method": "FLUSSSegmenter", "width": w})

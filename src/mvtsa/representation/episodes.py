"""Qualitative (episode) representation of process trends.

Qualitative trend analysis describes a signal by a sequence of *episodes*:
time intervals in which the signs of the first and second derivatives are
constant. The triangular representation of Cheung and Stephanopoulos (1990)
uses seven primitives,

====  ===========  ============  =====================
code  :math:`x'`   :math:`x''`   shape
====  ===========  ============  =====================
A     \\+           \\-            increasing, concave
B     \\-           \\-            decreasing, concave
C     \\-           \\+            decreasing, convex
D     \\+           \\+            increasing, convex
E     \\+           0             increasing, linear
F     \\-           0             decreasing, linear
G     0            0             steady
====  ===========  ============  =====================

so that {A, D, E} are increasing, {B, C, F} decreasing and {G} steady
episodes, as in Balaskó, Németh and Abonyi (2007). Episodes are extracted
from a Gaussian-filtered signal with dead zones around zero for the
derivatives; multivariate signals are first projected to their first
principal component (Balaskó et al., 2007) or treated variable by variable.
Episode sequences are compared by sequence alignment
(:func:`mvtsa.warping.align_episodes`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .._base import as_series

__all__ = ["PRIMITIVES", "DIRECTION", "Episode", "triangular_episodes", "episode_string", "size_classes",
           "QTA_SUBSTITUTION", "multivariate_episodes"]

PRIMITIVES = "ABCDEFG"
_SIGNS = {("+", "-"): "A", ("-", "-"): "B", ("-", "+"): "C", ("+", "+"): "D", ("+", "0"): "E", ("-", "0"): "F",
          ("0", "0"): "G", ("0", "+"): "G", ("0", "-"): "G"}
#: direction of every primitive: +1 increasing, -1 decreasing, 0 steady
DIRECTION = {"A": 1, "D": 1, "E": 1, "B": -1, "C": -1, "F": -1, "G": 0}


def _default_substitution() -> np.ndarray:
    """Substitution scores in [0, 10] following the rules of Balaskó et al.
    (2007): identical primitives 10, increasing vs decreasing 0, any episode
    vs steady 2; within one direction the score falls with the curvature
    difference (linear vs curved 6, concave vs convex 4) -- the latter values
    are the defaults of mvtsa."""
    S = np.zeros((7, 7))
    curv = {"A": -1, "B": -1, "C": 1, "D": 1, "E": 0, "F": 0, "G": 0}
    for i, a in enumerate(PRIMITIVES):
        for j, b in enumerate(PRIMITIVES):
            if a == b:
                S[i, j] = 10.0
            elif "G" in (a, b):
                S[i, j] = 2.0
            elif DIRECTION[a] != DIRECTION[b]:
                S[i, j] = 0.0
            else:
                S[i, j] = 6.0 if 0 in (curv[a], curv[b]) else 4.0
    return S


#: default 7x7 substitution score matrix (rows/columns in the order ABCDEFG)
QTA_SUBSTITUTION = _default_substitution()


@dataclass
class Episode:
    """One episode: primitive code, half-open sample range and magnitude
    (signed change of the signal over the episode)."""

    primitive: str
    start: int
    stop: int
    magnitude: float

    @property
    def duration(self) -> int:
        return self.stop - self.start


def _sign(v, eps):
    return np.where(v > eps, "+", np.where(v < -eps, "-", "0"))


def triangular_episodes(x, sigma: float | None = None, eps1: float | None = None, eps2: float | None = None,
                        min_duration: int | None = None) -> list[Episode]:
    """Episode sequence of a univariate signal.

    Parameters
    ----------
    x : array (T,) or (T, 1)
    sigma : float, optional
        Standard deviation of the Gaussian filter (0: no smoothing; default
        ``T/60``). Larger values remove small features and shorten the
        episode sequence (Balaskó et al. used 20 for 480 samples).
    eps1, eps2 : float, optional
        Dead zones of the first and second derivative (default: 5 % and 10 %
        of the standard deviation of the respective derivative).
    min_duration : int, optional
        Episodes shorter than this (default ``max(3, T/100)``) are merged into
        the neighbour with the same direction (or the longer neighbour).

    Examples
    --------
    >>> t = np.linspace(0.5, 2 * np.pi - 0.5, 200)
    >>> episode_string(triangular_episodes(np.sin(t), sigma=0))
    'ABFCD'
    """
    v = as_series(x)[:, 0]
    sigma = len(v) / 60.0 if sigma is None else sigma
    min_duration = max(3, len(v) // 100) if min_duration is None else int(min_duration)
    s = ndimage.gaussian_filter1d(v, sigma, mode="nearest") if sigma and sigma > 0 else v.copy()
    d1 = np.gradient(s)
    d2 = np.gradient(d1)
    e1 = 0.05 * (d1.std() or 1.0) if eps1 is None else eps1
    e2 = 0.10 * (d2.std() or 1.0) if eps2 is None else eps2
    s1, s2 = _sign(d1, e1), _sign(d2, e2)
    codes = np.array([_SIGNS[(a, b)] for a, b in zip(s1, s2, strict=True)])
    # run-length encode
    cps = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    b = np.r_[0, cps, len(codes)]
    runs = [[codes[b[i]], int(b[i]), int(b[i + 1])] for i in range(len(b) - 1)]
    # merge short runs
    changed = True
    while changed and len(runs) > 1:
        changed = False
        lens = [r[2] - r[1] for r in runs]
        i = int(np.argmin(lens))
        if lens[i] >= min_duration:
            break
        left = runs[i - 1] if i > 0 else None
        right = runs[i + 1] if i + 1 < len(runs) else None
        cand = [r for r in (left, right) if r is not None]
        same = [r for r in cand if DIRECTION[r[0]] == DIRECTION[runs[i][0]]]
        tgt = (same or sorted(cand, key=lambda r: r[2] - r[1], reverse=True))[0]
        if tgt is left:
            left[2] = runs[i][2]
        else:
            right[1] = runs[i][1]
        runs.pop(i)
        # fuse neighbours that now carry the same code
        k = 0
        while k < len(runs) - 1:
            if runs[k][0] == runs[k + 1][0]:
                runs[k][2] = runs[k + 1][2]
                runs.pop(k + 1)
            else:
                k += 1
        changed = True
    return [Episode(c, a, e, float(s[e - 1] - s[a])) for c, a, e in runs]


def episode_string(episodes: list[Episode]) -> str:
    """The primitive codes of an episode sequence as a string."""
    return "".join(e.primitive for e in episodes)


def size_classes(episodes: list[Episode], duration_thresholds=None, magnitude_thresholds=None) -> list[str]:
    """Size class (``"small"``, ``"medium"``, ``"large"``) of every episode
    from its duration and absolute magnitude. Thresholds default to the
    terciles of the sequence; the class is the larger of the two criteria."""
    dur = np.array([e.duration for e in episodes], float)
    mag = np.array([abs(e.magnitude) for e in episodes], float)
    dq = np.quantile(dur, [1 / 3, 2 / 3]) if duration_thresholds is None else np.asarray(duration_thresholds)
    mq = np.quantile(mag, [1 / 3, 2 / 3]) if magnitude_thresholds is None else np.asarray(magnitude_thresholds)
    names = ["small", "medium", "large"]
    out = []
    for d, m in zip(dur, mag, strict=True):
        k = max(int(np.searchsorted(dq, d, side="right")), int(np.searchsorted(mq, m, side="right")))
        out.append(names[min(k, 2)])
    return out


def multivariate_episodes(X, method: str = "pca", **kwargs):
    """Episodes of a multivariate signal: of the first principal component
    (``method="pca"``, as in Balaskó et al., 2007) or of every variable
    (``"each"``, returns a list of sequences)."""
    A = as_series(X)
    if method == "each":
        return [triangular_episodes(A[:, j], **kwargs) for j in range(A.shape[1])]
    Z = (A - A.mean(0)) / np.where(A.std(0) < 1e-12, 1.0, A.std(0))
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    pc = Z @ Vt[0]
    if np.corrcoef(pc, Z.sum(1))[0, 1] < 0:  # deterministic orientation
        pc = -pc
    return triangular_episodes(pc, **kwargs)

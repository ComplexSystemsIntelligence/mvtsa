"""Piecewise representations.

* :func:`paa` -- piecewise aggregate approximation (Keogh et al., 2001; Yi
  and Faloutsos, 2000): equal-length frames represented by their means;
* :func:`apca` -- adaptive piecewise constant approximation (Chakrabarti
  et al., 2002): variable-length constant segments (bottom-up L2);
* :class:`PLA` -- piecewise linear approximation (Keogh and Pazzani, 1998)
  with the segment means, slopes and angles used by the MPLA, SPLA and MDPLA
  measures of Bankó and Abonyi;
* :func:`pip` -- perceptually important points (Chung, Fu and Ng, 2001).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._base import Segmentation, as_series

__all__ = ["paa", "inverse_paa", "apca", "PLA", "pla", "pip"]


def paa(X, n_segments: int) -> np.ndarray:
    """PAA of every variable: ``(n_segments, n)`` frame means (frames of
    nearly equal length when ``T`` is not divisible)."""
    A = as_series(X)
    idx = np.array_split(np.arange(A.shape[0]), n_segments)
    return np.array([A[i].mean(0) for i in idx])


def inverse_paa(P, length: int) -> np.ndarray:
    """Step-function reconstruction of a PAA representation."""
    P = as_series(P)
    idx = np.array_split(np.arange(length), len(P))
    out = np.empty((length, P.shape[1]))
    for k, i in enumerate(idx):
        out[i] = P[k]
    return out


def apca(X, n_segments: int) -> Segmentation:
    """APCA: bottom-up segmentation with the L2 cost (segment means are
    ``Segmentation.to_frame(X)``)."""
    from ..segmentation.search import BottomUp

    return BottomUp("l2", n_segments=n_segments, initial_size=1).segment(X)


@dataclass
class PLA:
    """Piecewise linear approximation of a (multivariate) series.

    Attributes
    ----------
    segmentation : Segmentation
    intercepts, slopes, means : arrays (c, n)
        Line of every segment, :math:`x\\approx a+s\\,(t-t_{start})`, and its
        mean value.
    """

    segmentation: Segmentation
    intercepts: np.ndarray
    slopes: np.ndarray
    means: np.ndarray

    @property
    def angles(self) -> np.ndarray:
        """Slope angles :math:`\\arctan(s)` (radians), the trend feature of SPLA."""
        return np.arctan(self.slopes)

    def reconstruct(self) -> np.ndarray:
        n = self.slopes.shape[1]
        out = np.empty((self.segmentation.n_samples, n))
        for k, (a, b) in enumerate(self.segmentation.segments):
            t = np.arange(b - a)[:, None]
            out[a:b] = self.intercepts[k] + self.slopes[k] * t
        return out

    def __len__(self):
        return self.segmentation.n_segments


def pla(X, n_segments: int | None = None, max_error: float | None = None, method: str = "bottomup") -> PLA:
    """Piecewise linear approximation.

    Give ``n_segments`` or ``max_error`` (mean squared error per sample);
    ``method`` is ``"bottomup"``, ``"topdown"`` or ``"sliding"``."""
    from ..segmentation.search import BottomUp, SlidingWindow, TopDown

    A = as_series(X)
    if n_segments is None and max_error is None:
        raise ValueError("give n_segments or max_error")
    if max_error is not None and n_segments is None:
        if method == "sliding":
            seg = SlidingWindow("linear", max_error=max_error, normalize=True).segment(A)
        else:
            from ..simplify import simplify_pla

            seg = simplify_pla(A, max_error)
    elif method == "topdown":
        seg = TopDown("linear", n_segments=n_segments).segment(A)
    else:
        seg = BottomUp("linear", n_segments=n_segments, initial_size=2).segment(A)
    ints, slopes, means = [], [], []
    for a, b in seg.segments:
        S = A[a:b]
        t = np.arange(b - a, dtype=float)
        if b - a > 1:
            V = np.column_stack([np.ones(b - a), t])
            coef, *_ = np.linalg.lstsq(V, S, rcond=None)
            ints.append(coef[0])
            slopes.append(coef[1])
        else:
            ints.append(S[0])
            slopes.append(np.zeros(A.shape[1]))
        means.append(S.mean(0))
    return PLA(seg, np.array(ints), np.array(slopes), np.array(means))


def pip(x, k: int, distance: str = "vertical") -> np.ndarray:
    """Indices of the ``k`` perceptually important points of a univariate
    series: start with the end points and repeatedly add the point farthest
    from the line joining its neighbouring PIPs (``"vertical"`` or
    ``"euclidean"`` distance)."""
    v = as_series(x)[:, 0]
    T = len(v)
    k = min(k, T)
    pts = [0, T - 1]
    while len(pts) < k:
        pts.sort()
        best, arg = -1.0, None
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            if b - a < 2:
                continue
            t = np.arange(a + 1, b)
            line = v[a] + (v[b] - v[a]) * (t - a) / (b - a)
            if distance == "vertical":
                d = np.abs(v[t] - line)
            else:
                dx, dy = b - a, v[b] - v[a]
                d = np.abs(dy * (t - a) - dx * (v[t] - v[a])) / np.hypot(dx, dy)
            i = int(np.argmax(d))
            if d[i] > best:
                best, arg = float(d[i]), int(t[i])
        if arg is None:
            break
        pts.append(arg)
    return np.array(sorted(pts))

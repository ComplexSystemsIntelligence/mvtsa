"""Streaming segmentation.

* :class:`StreamSegmenter` -- runs any batch segmenter on a sliding buffer
  and reports change points in global time, each once (a practical way to
  deploy batch methods on streams);
* :class:`CUSUMDetector` -- multivariate CUSUM of standardized deviations
  from a reference (Page, 1954), the classical sequential detector of
  statistical process control;
* :class:`~mvtsa.segmentation.latent.RecursivePCASegmenter` -- on-line
  detection of homogeneous operation ranges (Dobos and Abonyi, 2012) --
  also has a ``partial_fit`` method.
"""

from __future__ import annotations

import numpy as np

from .._base import Segmentation, as_series

__all__ = ["StreamSegmenter", "CUSUMDetector"]


class StreamSegmenter:
    """Windowed application of a batch segmenter to a stream.

    Parameters
    ----------
    segmenter : segmenter object
    window : int
        Buffer length.
    step : int
        Re-segment after every ``step`` new samples.
    guard : int
        Change points closer than ``guard`` samples to the buffer end are
        postponed (they may move once more data arrive); change points within
        ``guard`` of an already reported one are ignored.
    """

    def __init__(self, segmenter, window: int = 500, step: int = 50, guard: int = 20):
        self.segmenter = segmenter
        self.window = window
        self.step = step
        self.guard = guard
        self.reset()

    def reset(self):
        self._buf: list[np.ndarray] = []
        self._t0 = 0
        self._since = 0
        self.change_points_: list[int] = []
        return self

    def partial_fit(self, x) -> list[int]:
        """Add samples (one row or a block); returns newly reported change points."""
        A = as_series(x) if np.ndim(x) > 1 else np.asarray(x, float)[None, :]
        new = []
        for row in A:
            self._buf.append(row)
            self._since += 1
            if len(self._buf) > self.window:
                self._buf.pop(0)
                self._t0 += 1
            if self._since >= self.step and len(self._buf) >= min(self.window, 4 * self.guard):
                self._since = 0
                seg = self.segmenter.segment(np.array(self._buf))
                for c in seg.change_points:
                    g = int(c) + self._t0
                    if c > len(self._buf) - self.guard:
                        continue
                    if all(abs(g - r) > self.guard for r in self.change_points_):
                        self.change_points_.append(g)
                        new.append(g)
        return new

    def segment(self, X) -> Segmentation:
        self.reset()
        A = as_series(X)
        for row in A:
            self.partial_fit(row)
        return Segmentation(sorted(self.change_points_), A.shape[0], meta={"method": "StreamSegmenter"})


class CUSUMDetector:
    """Multivariate CUSUM change detector.

    The statistic accumulates the excess of the squared Mahalanobis distance
    of new samples from a reference distribution,
    :math:`S_t=\\max(0,S_{t-1}+m_t-n-k)`, and signals when it exceeds ``h``;
    after a signal the reference is re-estimated from the next ``warmup``
    samples.

    Parameters
    ----------
    k : float
        Allowance (slack) per sample, in units of the expected distance.
    h : float
        Decision limit.
    warmup : int
        Samples used to estimate the reference mean and covariance.
    """

    def __init__(self, k: float = 0.5, h: float = 20.0, warmup: int = 50):
        self.k = k
        self.h = h
        self.warmup = warmup

    def segment(self, X) -> Segmentation:
        A = as_series(X)
        T, n = A.shape
        cps = []
        stat = np.zeros(T)
        start = 0
        S = 0.0
        ref = None
        for t in range(T):
            if ref is None:
                if t - start + 1 >= self.warmup:
                    B = A[start:t + 1]
                    mu = B.mean(0)
                    C = np.cov(B.T).reshape(n, n) + 1e-6 * np.eye(n)
                    ref = (mu, np.linalg.inv(C))
                    S = 0.0
                continue
            d = A[t] - ref[0]
            m = float(d @ ref[1] @ d)
            S = max(0.0, S + m - n - self.k * n)
            stat[t] = S
            if S > self.h:
                cps.append(t)
                start = t
                ref = None
        self.statistic_ = stat
        return Segmentation(cps, T, meta={"method": "CUSUMDetector"})

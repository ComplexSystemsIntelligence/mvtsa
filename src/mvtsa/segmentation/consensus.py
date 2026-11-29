"""Consensus (ensemble) segmentation.

Different segmenters, costs and parameter settings disagree, and on real
data none of them is reliably the best (Chavelli et al., 2026, found no
single detector dominating a 592-series benchmark). The consensus of an
ensemble is more robust than any member: every member votes for its change
points with a kernel of bandwidth ``h``; the *boundary agreement* profile

.. math:: a(t)=\\frac{1}{\\sum_m w_m}\\sum_m w_m\\max_{c\\in C_m}
          \\exp\\Bigl(-\\frac{(t-c)^2}{2h^2}\\Bigr)

is the weighted fraction of members that place a change point near ``t``;
its peaks above a threshold are the consensus change points. The profile
also quantifies the uncertainty of every boundary.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .._base import BaseSegmenter, Segmentation, as_series

__all__ = ["boundary_agreement", "ConsensusSegmenter"]


def boundary_agreement(segmentations, n_samples: int, bandwidth: float = 10.0, weights=None) -> np.ndarray:
    """Boundary agreement profile of a list of segmentations (or change point
    arrays) of the same series."""
    t = np.arange(n_samples)
    w = np.ones(len(segmentations)) if weights is None else np.asarray(weights, float)
    prof = np.zeros(n_samples)
    for wi, s in zip(w, segmentations, strict=True):
        cps = s.change_points if hasattr(s, "change_points") else np.asarray(s)
        if len(cps) == 0:
            continue
        k = np.exp(-0.5 * ((t[:, None] - np.asarray(cps)[None, :]) / bandwidth) ** 2).max(1)
        prof += wi * k
    return prof / max(w.sum(), 1e-12)


class ConsensusSegmenter(BaseSegmenter):
    """Ensemble segmentation by boundary agreement.

    Parameters
    ----------
    segmenters : list of segmenters
        Members of the ensemble (any objects with ``segment(X)``).
    bandwidth : float or "auto"
        Kernel bandwidth in samples (``"auto"``: 1 % of the series length,
        at least 3).
    threshold : float
        Minimal agreement of a consensus change point (0.5 = majority).
    n_segments : int, optional
        Keep the ``n_segments - 1`` highest peaks instead of thresholding.
    weights : array, optional
        Member weights.

    Attributes
    ----------
    agreement_ : array (T,)
    members_ : list of Segmentation
    """

    def __init__(self, segmenters, bandwidth="auto", threshold: float = 0.5, n_segments: int | None = None,
                 weights=None):
        self.segmenters = segmenters
        self.bandwidth = bandwidth
        self.threshold = threshold
        self.n_segments = n_segments
        self.weights = weights

    def _segment(self, X):
        A = as_series(X)
        T = A.shape[0]
        members = []
        for s in self.segmenters:
            try:
                members.append(s.segment(A))
            except Exception as exc:  # noqa: BLE001 - a failing member is reported, not fatal
                members.append(Segmentation([], T, meta={"method": type(s).__name__, "error": repr(exc)}))
        self.members_ = members
        h = max(3.0, 0.01 * T) if self.bandwidth == "auto" else float(self.bandwidth)
        self.bandwidth_ = h
        prof = boundary_agreement(members, T, h, self.weights)
        self.agreement_ = prof
        peaks, _ = find_peaks(np.r_[0, prof, 0], distance=max(1, int(2 * h)))
        peaks = peaks - 1
        peaks = peaks[(peaks > 0) & (peaks < T)]
        if self.n_segments is not None:
            peaks = peaks[np.argsort(prof[peaks])[::-1][: max(0, self.n_segments - 1)]]
        else:
            peaks = peaks[prof[peaks] >= self.threshold]
        cps = np.sort(peaks)
        return Segmentation(cps, T, scores=prof[cps], meta={"method": "ConsensusSegmenter", "n_members": len(members)})

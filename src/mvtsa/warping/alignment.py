"""Alignment of symbolic and episode sequences.

Balaskó, Bankó and Abonyi (2007) compared process trends by aligning their
episode sequences with the global pairwise alignment of bioinformatics
(Needleman and Wunsch, 1970): substitutions of primitives are scored by a
similarity matrix (10 for identical primitives, 0 for opposite directions,
2 against the steady primitive, scaled down for small and medium episodes),
gaps are slightly penalized, and the score is normalized by the length of
the shorter sequence, so that :math:`1-\\text{score}/10` is a dissimilarity.

:func:`episode_dtw` is an extension introduced in mvtsa: DTW over episode
sequences whose local cost combines the primitive dissimilarity with the
relative differences of the durations and magnitudes, so that the timing
and the size of the qualitative features also count.
"""

from __future__ import annotations

import numpy as np

from ..representation.episodes import PRIMITIVES, QTA_SUBSTITUTION, Episode, size_classes
from . import _dp
from .dtw import dtw_path

__all__ = ["align", "align_episodes", "episode_distance", "episode_dtw"]

_SIZE_FACTOR = {"small": 1 / 3, "medium": 2 / 3, "large": 1.0}


def _traceback(F, S, gap, local=False):
    n, m = S.shape
    if local:
        i, j = np.unravel_index(int(np.argmax(F)), F.shape)
    else:
        i, j = n, m
    pairs = []
    while i > 0 and j > 0:
        if local and F[i, j] <= 0:
            break
        if np.isclose(F[i, j], F[i - 1, j - 1] + S[i - 1, j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif np.isclose(F[i, j], F[i - 1, j] - gap):
            pairs.append((i - 1, -1))
            i -= 1
        else:
            pairs.append((-1, j - 1))
            j -= 1
    if not local:
        while i > 0:
            pairs.append((i - 1, -1))
            i -= 1
        while j > 0:
            pairs.append((-1, j - 1))
            j -= 1
    return pairs[::-1]


def align(a, b, substitution, gap: float = 1.0, method: str = "global", alphabet=None):
    """Pairwise alignment of two symbol sequences.

    Parameters
    ----------
    a, b : sequences of symbols
    substitution : array (k, k) or callable ``f(s, t) -> score``
    gap : float
        Linear gap penalty (subtracted).
    method : {"global", "local"}
        Needleman--Wunsch or Smith--Waterman.
    alphabet : sequence, optional
        Symbol order of a substitution matrix.

    Returns
    -------
    score : float
    pairs : list of (i, j)
        Aligned positions; ``-1`` marks a gap.
    """
    if callable(substitution):
        S = np.array([[substitution(s, t) for t in b] for s in a], float)
    else:
        alph = list(alphabet) if alphabet is not None else list(PRIMITIVES)
        idx = {s: k for k, s in enumerate(alph)}
        M = np.asarray(substitution, float)
        S = np.array([[M[idx[s], idx[t]] for t in b] for s in a], float)
    S = np.ascontiguousarray(S.reshape(len(a), len(b)))
    if method == "global":
        F = _dp.needleman_wunsch(S, float(gap))
        return float(F[-1, -1]), _traceback(F, S, gap)
    if method == "local":
        H = _dp.smith_waterman(S, float(gap))
        return float(H.max()), _traceback(H, S, gap, local=True)
    raise ValueError("method must be 'global' or 'local'")


def align_episodes(e1: list[Episode], e2: list[Episode], gap: float = 0.1, method: str = "global",
                   use_size: bool = True, substitution=None, size_thresholds=None):
    """Alignment of two episode sequences (Balaskó, Bankó and Abonyi, 2007).

    Returns ``(normalized_score, pairs)`` and the aligned episode pairs. The
    score is scaled so that a perfect alignment gives 10: without size
    weighting it is divided by the length of the shorter sequence, as in
    Balaskó et al.; with ``use_size`` a substitution score is multiplied by
    1/3 or 2/3 when the smaller of the two episodes is "small" or "medium"
    (size classes from the terciles of the pooled durations and magnitudes,
    or from ``size_thresholds = (duration_thresholds, magnitude_thresholds)``),
    and the score is divided by the smaller of the two size-weighted
    sequence lengths :math:`\\sum_i f_i`, so that identical sequences still
    score 10 while small episodes count less."""
    M = QTA_SUBSTITUTION if substitution is None else np.asarray(substitution, float)
    if use_size:
        if size_thresholds is None:
            dur = np.array([e.duration for e in e1 + e2], float)
            mag = np.array([abs(e.magnitude) for e in e1 + e2], float)
            th = (np.quantile(dur, [1 / 3, 2 / 3]), np.quantile(mag, [1 / 3, 2 / 3]))
        else:
            th = size_thresholds
        c1, c2 = size_classes(e1, *th), size_classes(e2, *th)
    idx = {s: k for k, s in enumerate(PRIMITIVES)}

    def sub(i, j):
        s = M[idx[e1[i].primitive], idx[e2[j].primitive]]
        if use_size:
            s *= min(_SIZE_FACTOR[c1[i]], _SIZE_FACTOR[c2[j]])
        return s

    S = np.array([[sub(i, j) for j in range(len(e2))] for i in range(len(e1))], float).reshape(len(e1), len(e2))
    score, pairs = align(range(len(e1)), range(len(e2)), lambda i, j: S[i, j], gap=gap, method=method)
    if use_size:
        w1 = sum(_SIZE_FACTOR[c] for c in c1)
        w2 = sum(_SIZE_FACTOR[c] for c in c2)
        norm = max(min(w1, w2), 1e-12)
    else:
        norm = max(min(len(e1), len(e2)), 1)
    return float(min(score / norm, 10.0)), pairs


def episode_distance(e1, e2, **kwargs) -> float:
    """Dissimilarity :math:`1-\\text{score}/10` of two episode sequences."""
    s, _ = align_episodes(e1, e2, **kwargs)
    return float(max(0.0, 1.0 - s / 10.0))


def episode_dtw(e1: list[Episode], e2: list[Episode], w_primitive: float = 1.0, w_duration: float = 0.5,
                w_magnitude: float = 0.5, return_path: bool = False):
    """DTW over episode sequences (an mvtsa extension).

    Local cost of episodes :math:`a, b`:
    :math:`w_p(1-S_{ab}/10)+w_d\\,\\lvert\\log(L_a/L_b)\\rvert+w_m\\,
    \\lvert m_a-m_b\\rvert/(\\lvert m_a\\rvert+\\lvert m_b\\rvert)`."""
    idx = {s: k for k, s in enumerate(PRIMITIVES)}
    C = np.empty((len(e1), len(e2)))
    for i, a in enumerate(e1):
        for j, b in enumerate(e2):
            dp = 1.0 - QTA_SUBSTITUTION[idx[a.primitive], idx[b.primitive]] / 10.0
            dd = abs(np.log(max(a.duration, 1) / max(b.duration, 1)))
            den = abs(a.magnitude) + abs(b.magnitude)
            dm = abs(a.magnitude - b.magnitude) / den if den > 0 else 0.0
            C[i, j] = w_primitive * dp + w_duration * dd + w_magnitude * dm
    r = dtw_path(C, None, metric="precomputed")
    return (r.distance, r.path) if return_path else r.distance

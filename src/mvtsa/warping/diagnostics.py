"""Diagnostics of warping paths.

An alignment is pathological when one sample is matched to a long stretch
of the other series (a *singularity*). Bankó (2015, Section 5.3) proposed
the *tightness of warping* to compare local dissimilarity measures from this
point of view: the summed warping path lengths of all pairwise comparisons
of a data set divided by the summed minimal (diagonal) lengths,

.. math:: ToW(A,d_m)=\\frac{\\sum_{i}l_i}{\\sum_i\\max(m_i,n_i)},

which is 1 when every path lies on the diagonal and grows with the amount of
warping. The functions below compute it together with other path
statistics: warping amount, longest horizontal/vertical runs, area between
the path and the diagonal, and a combined pathology index.
"""

from __future__ import annotations

import numpy as np

from .._base import as_collection

__all__ = ["path_statistics", "tightness_of_warping", "warping_function"]


def _runs(steps):
    """Lengths of the maximal runs of equal values in a boolean array."""
    if len(steps) == 0:
        return np.array([0])
    v = np.r_[False, steps, False].astype(int)
    d = np.diff(v)
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return stops - starts if len(starts) else np.array([0])


def path_statistics(path, n: int | None = None, m: int | None = None) -> dict[str, float]:
    """Statistics of one warping path ``(L, 2)``.

    Returns ``length``, ``tightness`` (``L / max(n, m)``), ``warping_amount``
    (fraction of non-diagonal steps), ``max_horizontal`` and
    ``max_vertical`` (longest runs of steps along one axis, i.e. the
    largest singularity), ``area`` (mean absolute deviation of the path from
    the diagonal of the ``n x m`` grid, in fractions of the length) and
    ``pathology`` = longest singularity divided by the shorter length.
    """
    P = np.asarray(path)
    n = int(P[:, 0].max() + 1) if n is None else n
    m = int(P[:, 1].max() + 1) if m is None else m
    d = np.diff(P, axis=0)
    hor = (d[:, 0] == 0) & (d[:, 1] > 0)
    ver = (d[:, 1] == 0) & (d[:, 0] > 0)
    diag = (d[:, 0] > 0) & (d[:, 1] > 0)
    u = P[:, 0] / max(n - 1, 1)
    v = P[:, 1] / max(m - 1, 1)
    mh, mv = int(_runs(hor).max()), int(_runs(ver).max())
    return {
        "length": float(len(P)),
        "tightness": float(len(P) / max(n, m)),
        "warping_amount": float(1.0 - diag.mean()) if len(d) else 0.0,
        "max_horizontal": float(mh),
        "max_vertical": float(mv),
        "area": float(np.mean(np.abs(u - v))),
        "pathology": float(max(mh, mv) / max(min(n, m), 1)),
    }


def tightness_of_warping(collection, path_fn, pairs="all", max_pairs: int | None = None, random_state=None) -> float:
    """Tightness of warping (ToW) of a data set under one local dissimilarity.

    Parameters
    ----------
    collection : collection of series, or of anything ``path_fn`` accepts
    path_fn : callable
        ``path_fn(a, b) -> path`` returning the ``(L, 2)`` warping path of two
        items (e.g. ``lambda a, b: dtw_path(a, b).path`` or
        ``CBDTW(...).path``); the path refers to the elements compared
        (samples or segments).
    pairs : "all" or list of (i, j)
    max_pairs : int, optional
        Random subset of the pairs.
    """
    items = collection if not isinstance(collection, np.ndarray) else as_collection(collection)
    N = len(items)
    if pairs == "all":
        P = [(i, j) for i in range(N) for j in range(i + 1, N)]
    else:
        P = list(pairs)
    if max_pairs is not None and len(P) > max_pairs:
        rng = np.random.default_rng(random_state)
        P = [P[k] for k in rng.choice(len(P), max_pairs, replace=False)]
    num = den = 0.0
    for i, j in P:
        path = np.asarray(path_fn(items[i], items[j]))
        n = int(path[:, 0].max() + 1)
        m = int(path[:, 1].max() + 1)
        num += len(path)
        den += max(n, m)
    return float(num / den) if den else 1.0


def warping_function(path, n: int | None = None) -> np.ndarray:
    """Warping function :math:`\\varphi(i)`: the mean index of the second
    series aligned to sample ``i`` of the first."""
    P = np.asarray(path)
    n = int(P[:, 0].max() + 1) if n is None else n
    acc = np.zeros(n)
    cnt = np.zeros(n)
    np.add.at(acc, P[:, 0], P[:, 1])
    np.add.at(cnt, P[:, 0], 1)
    return acc / np.maximum(cnt, 1)

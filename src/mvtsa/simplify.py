"""Simplification of segmentations, representations and models.

Analysis results are often more detailed than useful: short spurious
segments, state labels that flicker, a piecewise linear approximation with
more pieces than needed, PCA models with superfluous components, reference
collections that are too large for fast nearest-neighbour search. The
functions below simplify them in a controlled, measurable way.
"""

from __future__ import annotations

import numpy as np

from ._base import Segmentation, as_series

__all__ = [
    "smooth_states",
    "merge_short_segments",
    "prune_change_points",
    "reduce_segments",
    "simplify_pla",
    "compression_report",
    "reduce_components",
    "select_prototypes",
]


def smooth_states(labels, min_duration: int) -> np.ndarray:
    """Absorb runs shorter than ``min_duration`` samples into a neighbouring
    run (the longer neighbour), repeatedly, until all runs are long enough.

    >>> smooth_states([0, 0, 0, 1, 0, 0, 2, 2, 2], 2).tolist()
    [0, 0, 0, 0, 0, 0, 2, 2, 2]
    """
    lab = np.asarray(labels).copy()
    if min_duration <= 1 or len(lab) == 0:
        return lab
    while True:
        cps = np.flatnonzero(lab[1:] != lab[:-1]) + 1
        b = np.r_[0, cps, len(lab)]
        lens = np.diff(b)
        if len(lens) == 1 or lens.min() >= min_duration:
            return lab
        i = int(np.argmin(lens))
        left = lens[i - 1] if i > 0 else -1
        right = lens[i + 1] if i + 1 < len(lens) else -1
        src = b[i - 1] if left >= right else b[i + 1]
        lab[b[i]:b[i + 1]] = lab[src]


def merge_short_segments(segmentation: Segmentation, min_length: int, X=None, cost="l2") -> Segmentation:
    """Remove change points so that every segment has at least ``min_length``
    samples. A short segment is merged with the neighbour for which the
    merged segment is cheaper under ``cost`` (if ``X`` is given), otherwise
    with its shorter neighbour."""
    from .segmentation.costs import get_cost

    cps = list(segmentation.change_points)
    T = segmentation.n_samples
    c = get_cost(cost).fit(X) if X is not None else None
    while cps:
        b = [0, *cps, T]
        lens = np.diff(b)
        i = int(np.argmin(lens))
        if lens[i] >= min_length:
            break
        if i == 0:
            cps.pop(0)
        elif i == len(lens) - 1:
            cps.pop(-1)
        elif c is not None:
            left = c.error(b[i - 1], b[i + 1]) - c.error(b[i - 1], b[i]) - c.error(b[i], b[i + 1])
            right = c.error(b[i], b[i + 2]) - c.error(b[i], b[i + 1]) - c.error(b[i + 1], b[i + 2])
            cps.pop(i - 1 if left <= right else i)
        else:
            cps.pop(i - 1 if lens[i - 1] <= lens[i + 1] else i)
    return Segmentation(cps, T, meta=dict(segmentation.meta, simplified="merge_short_segments"))


def prune_change_points(segmentation: Segmentation, X, cost="l2", min_gain: float | None = None,
                        relative: float = 0.01) -> Segmentation:
    """Remove change points whose removal increases the total cost by less
    than ``min_gain`` (default: ``relative`` times the cost of the unsegmented
    series), weakest first."""
    from .segmentation.costs import get_cost

    A = as_series(X)
    c = get_cost(cost).fit(A)
    T = A.shape[0]
    thr = relative * c.error(0, T) if min_gain is None else float(min_gain)
    cps = list(segmentation.change_points)
    while cps:
        b = [0, *cps, T]
        gains = [c.error(b[i - 1], b[i + 1]) - c.error(b[i - 1], b[i]) - c.error(b[i], b[i + 1])
                 for i in range(1, len(b) - 1)]
        k = int(np.argmin(gains))
        if gains[k] >= thr:
            break
        cps.pop(k)
    return Segmentation(cps, T, meta=dict(segmentation.meta, simplified="prune_change_points"))


def reduce_segments(tree, keep: float = 0.95) -> Segmentation:
    """Coarsest level of a bottom-up merge hierarchy whose *explained* cost
    reduction is at least ``keep`` of the finest level's:
    :math:`(cost_1-cost_c)/(cost_1-cost_{K}) \\ge` keep."""
    curve = tree.cost_curve()
    ks = sorted(curve)
    c1, cK = curve[ks[0]], curve[ks[-1]]
    span = c1 - cK
    for c in ks:
        if span <= 0 or (c1 - curve[c]) / span >= keep:
            return tree.segmentation(c)
    return tree.segmentation(ks[-1])


def simplify_pla(X, max_error: float, method: str = "bottomup", normalize: bool = True) -> Segmentation:
    """Piecewise linear approximation with the fewest segments whose mean
    squared error per sample stays below ``max_error``."""
    from .segmentation.costs import CostLinear
    from .segmentation.search import BottomUp

    A = as_series(X)
    T = A.shape[0]
    bu = BottomUp(CostLinear(), initial_size=2)
    tree = bu.full_tree(A)
    curve = tree.cost_curve()
    for c in sorted(curve):
        err = curve[c] / (T * A.shape[1]) if normalize else curve[c]
        if err <= max_error:
            return tree.segmentation(c)
    return tree.segmentation(max(curve))


def compression_report(X, segmentation: Segmentation, kind: str = "linear") -> dict:
    """Compression ratio and reconstruction error of a piecewise constant
    (``"mean"``) or linear (``"linear"``) representation."""
    A = as_series(X)
    T, n = A.shape
    R = np.empty_like(A)
    for a, b in segmentation.segments:
        S = A[a:b]
        if kind == "linear" and b - a > 1:
            t = np.arange(b - a)
            V = np.column_stack([np.ones(b - a), t])
            coef, *_ = np.linalg.lstsq(V, S, rcond=None)
            R[a:b] = V @ coef
        else:
            R[a:b] = S.mean(0)
    per = 2 if kind == "linear" else 1
    n_params = segmentation.n_segments * (per * n + 1)
    rmse = float(np.sqrt(np.mean((A - R) ** 2)))
    return {"compression_ratio": float(T * n / n_params), "rmse": rmse,
            "nrmse": rmse / float(np.std(A) or 1.0), "n_parameters": int(n_params), "reconstruction": R}


def reduce_components(model, explained: float = 0.9):
    """Return a copy of a fitted :class:`~mvtsa.representation.PCAModel`
    keeping the fewest components that explain ``explained`` of the variance."""
    import copy

    from .representation.pca_models import resolve_n_components

    m = copy.deepcopy(model)
    p = resolve_n_components(m.eigenvalues_, explained)
    m.n_components_ = p
    m.components_ = m.all_components_[:, :p]
    tot = m.eigenvalues_.sum()
    m.explained_variance_ratio_ = m.eigenvalues_[:p] / tot if tot > 0 else np.zeros(p)
    return m


def select_prototypes(D, labels=None, n_per_class: int = 3) -> np.ndarray:
    """Indices of representative series: the ``n_per_class`` medoids of every
    class (or of the whole set) under the distance matrix ``D``, selected
    greedily (k-medoids BUILD step). Shrinks a reference collection for fast
    nearest-neighbour classification."""
    D = np.asarray(D, float)
    labels = np.zeros(len(D), int) if labels is None else np.asarray(labels)
    chosen = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        sub = D[np.ix_(idx, idx)]
        sel: list[int] = []
        best = np.full(len(idx), np.inf)
        for _ in range(min(n_per_class, len(idx))):
            gains = [np.sum(np.minimum(best, sub[:, j])) if j not in sel else np.inf for j in range(len(idx))]
            j = int(np.argmin(gains))
            sel.append(j)
            best = np.minimum(best, sub[:, j])
        chosen.extend(idx[sel].tolist())
    return np.array(sorted(chosen))

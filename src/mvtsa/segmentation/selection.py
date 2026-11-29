"""Choosing the number of segments.

* :func:`cost_curve` -- total cost against the number of segments, read
  from one bottom-up merge hierarchy;
* :func:`relative_reduction` -- the relative reduction rate of the modelling
  error, :math:`RR(c)=(cost_{c-1}-cost_c)/cost_{c-1}` (Bankó, 2015, eq. 3.2);
* :func:`knee_point` -- the "elbow" of a decreasing curve (Kneedle;
  Satopää et al., 2011);
* :func:`permutation_test_segments` -- is the improvement from ``c-1`` to
  ``c`` segments larger than what structureless data would give? (after
  Vasko and Toivonen, 2002);
* :func:`select_n_segments` -- one entry point for all rules, including
  information criteria (BIC) and the persistence of change points in the
  merge hierarchy;
* :func:`penalty_path` -- number of change points of PELT as a function of
  the penalty (in the spirit of CROPS, Haynes et al., 2017).
"""

from __future__ import annotations

import numpy as np

from .._base import as_series, check_random_state
from .costs import get_cost
from .search import PELT, BottomUp

__all__ = ["cost_curve", "relative_reduction", "knee_point", "permutation_test_segments", "select_n_segments",
           "penalty_path"]


def cost_curve(X, cost="l2", max_segments: int = 20, initial_size: int | None = None, cost_params=None) -> dict[int, float]:
    """Total cost of the bottom-up segmentation for ``1..max_segments``
    segments (one merge run)."""
    bu = BottomUp(cost, initial_size=initial_size, cost_params=cost_params)
    tree = bu.full_tree(X)
    cc = tree.cost_curve()
    return {c: v for c, v in sorted(cc.items()) if c <= max_segments}


def relative_reduction(curve: dict[int, float]) -> dict[int, float]:
    """Relative reduction rate :math:`RR(c)` of a cost curve."""
    ks = sorted(curve)
    out = {}
    for a, b in zip(ks[:-1], ks[1:], strict=True):
        prev = curve[a]
        out[b] = float((prev - curve[b]) / prev) if prev > 0 else 0.0
    return out


def knee_point(x, y, direction: str = "decreasing") -> float:
    """Knee of a convex decreasing (or concave increasing) curve: the point
    farthest from the chord between the end points of the normalized curve."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3:
        return float(x[0])
    xn = (x - x.min()) / max(np.ptp(x), 1e-12)
    yn = (y - y.min()) / max(np.ptp(y), 1e-12)
    if direction == "decreasing":
        yn = 1 - yn  # becomes increasing concave
    diff = yn - xn
    return float(x[int(np.argmax(diff))])


def permutation_test_segments(X, cost="l2", max_segments: int = 10, n_permutations: int = 50, alpha: float = 0.05,
                              initial_size: int | None = None, cost_params=None, random_state=None) -> dict:
    """Permutation test for the number of segments.

    For every ``c`` the observed cost reduction from ``c-1`` to ``c``
    segments is compared with the reductions obtained after randomly
    permuting the samples *inside* each segment of the ``(c-1)``-segmentation,
    which keeps the coarser structure but destroys the finer one. Returns
    the p-values and the largest ``c`` up to which all tests are
    significant.
    """
    rng = check_random_state(random_state)
    A = as_series(X)
    bu = BottomUp(cost, initial_size=initial_size, cost_params=cost_params)
    tree = bu.full_tree(A)
    curve = tree.cost_curve()
    pvals = {}
    chosen = 1
    for c in range(2, max_segments + 1):
        if c not in curve or c - 1 not in curve:
            break
        obs = curve[c - 1] - curve[c]
        coarse = tree.segmentation(c - 1)
        count = 0
        for _ in range(n_permutations):
            P = A.copy()
            for a, b in coarse.segments:
                P[a:b] = P[a:b][rng.permutation(b - a)]
            ccp = BottomUp(cost, initial_size=initial_size, cost_params=cost_params).full_tree(P).cost_curve()
            red = ccp.get(c - 1, np.nan) - ccp.get(c, np.nan)
            count += red >= obs
        p = (count + 1) / (n_permutations + 1)
        pvals[c] = float(p)
        if p <= alpha and chosen == c - 1:
            chosen = c
    return {"n_segments": chosen, "p_values": pvals, "cost_curve": curve}


def select_n_segments(X, cost="l2", method: str = "knee", max_segments: int = 20, rr_threshold: float = 0.05,
                      initial_size: int | None = None, cost_params=None, **kwargs) -> tuple[int, dict]:
    """Choose the number of segments of a cost-based segmentation.

    Parameters
    ----------
    method : {"knee", "rr", "bic", "permutation", "persistence"}
        ``"knee"``: elbow of the cost curve; ``"rr"``: the largest ``c`` whose
        relative reduction still exceeds ``rr_threshold``; ``"bic"``: minimal
        :math:`T\\log(cost/T)+k\\,c\\log T` (Gaussian errors); ``"permutation"``:
        :func:`permutation_test_segments`; ``"persistence"``: the largest gap of the
        logarithmic persistence (merge-cost lifetime) of the change points of
        the merge hierarchy.

    Returns
    -------
    n_segments : int
    info : dict
        Cost curve, relative reductions and method-specific values.
    """
    A = as_series(X)
    bu = BottomUp(cost, initial_size=initial_size, cost_params=cost_params)
    tree = bu.full_tree(A)
    curve = {c: v for c, v in sorted(tree.cost_curve().items()) if c <= max_segments}
    rr = relative_reduction(curve)
    info = {"cost_curve": curve, "relative_reduction": rr}
    ks = sorted(curve)
    if method == "knee":
        n = int(knee_point(ks, [curve[k] for k in ks]))
    elif method == "rr":
        # the last c before the first insignificant relative reduction
        n = max(rr) if rr else 1
        for c in sorted(rr):
            if rr[c] < rr_threshold:
                n = c - 1
                break
    elif method == "bic":
        T = A.shape[0]
        k = get_cost(cost, **(cost_params or {})).fit(A).n_params()
        bic = {c: T * np.log(max(v, 1e-12) / T) + k * c * np.log(T) for c, v in curve.items()}
        info["bic"] = bic
        n = min(bic, key=bic.get)
    elif method == "permutation":
        res = permutation_test_segments(A, cost, max_segments=min(max_segments, 12), initial_size=initial_size,
                                        cost_params=cost_params, **kwargs)
        info.update(res)
        n = res["n_segments"]
    elif method == "persistence":
        pers = sorted(tree.persistence().values(), reverse=True)
        pers = np.asarray(pers[: max_segments - 1], dtype=float)
        if len(pers) < 2:
            n = len(pers) + 1
        else:
            lp = np.log(np.maximum(pers, 1e-12 * max(pers[0], 1e-300)))
            gaps = -np.diff(lp)
            n = int(np.argmax(gaps)) + 2
        info["persistence"] = pers.tolist()
    else:
        raise ValueError(f"unknown method {method!r}")
    return int(n), info


def penalty_path(X, cost="l2", penalties=None, cost_params=None, jump: int = 5) -> dict[float, int]:
    """Number of change points found by PELT for a range of penalties."""
    A = as_series(X)
    if penalties is None:
        c = get_cost(cost, **(cost_params or {})).fit(A)
        base = c.error(0, A.shape[0]) / A.shape[0]
        penalties = np.geomspace(base * 0.5, base * A.shape[0] / 4, 15)
    out = {}
    for b in penalties:
        seg = PELT(cost, penalty=float(b), jump=jump, cost_params=cost_params).segment(A)
        out[float(b)] = len(seg.change_points)
    return out

"""Search strategies for cost-based segmentation.

Each strategy minimizes the sum of segment costs of any cost function of
:mod:`mvtsa.segmentation.costs`:

* :class:`BottomUp` -- greedy merging of adjacent segments (Keogh et al.,
  2001); records the whole merge hierarchy (:class:`MergeTree`), from which
  every coarser segmentation, the cost curve and the persistence of every
  change point follow at no extra cost;
* :class:`TopDown` -- binary segmentation (Scott and Knott, 1974);
* :class:`SlidingWindow` and :class:`SWAB` -- on-line growth of segments up
  to an error bound (Keogh et al., 2001);
* :class:`OptimalPartition` -- exact dynamic programming (Bellman, 1961;
  Auger and Lawrence, 1989);
* :class:`PELT` -- pruned exact linear time search with a penalty (Killick,
  Fearnhead and Eckley, 2012);
* :class:`WindowDiscrepancy` -- local two-sample discrepancy profile with
  peak picking (Truong, Oudre and Vayatis, 2020).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks

from .._base import BaseSegmenter, Segmentation
from .costs import get_cost

__all__ = [
    "MergeTree",
    "BottomUp",
    "TopDown",
    "SlidingWindow",
    "SWAB",
    "OptimalPartition",
    "PELT",
    "WindowDiscrepancy",
    "bic_penalty",
]


def bic_penalty(cost, X=None) -> float:
    """BIC-type penalty for PELT: ``n_params * log(T) * sigma2``.

    ``sigma2`` is a robust noise variance (median absolute deviation of first
    differences) for least-squares costs and 1 for likelihood costs."""
    if X is not None and not hasattr(cost, "X_"):
        cost.fit(X)
    T = cost.n_samples_
    k = cost.n_params()
    if getattr(cost, "name", "") in ("normal",):
        return float(k * np.log(T))
    A = cost.X_
    d = np.diff(A, axis=0)
    mad = np.median(np.abs(d - np.median(d, axis=0)), axis=0) / 0.6745 / np.sqrt(2)
    sigma2 = float(np.mean(mad**2)) if np.any(mad > 0) else float(np.var(A) or 1.0)
    return float(2.0 * k * np.log(T) * max(sigma2, 1e-12))


@dataclass
class MergeTree:
    """Hierarchy of segmentations produced by bottom-up merging.

    Attributes
    ----------
    initial : array of int
        Change points of the initial (finest) segmentation.
    removed : array of int
        Change point removed by every merge step, in merge order.
    criterion : array of float
        Merge criterion (cost increase) of every step.
    total_cost : array of float
        ``total_cost[k]`` is the total cost after ``k`` merges
        (``total_cost[0]`` is the cost of the initial segmentation).
    n_samples : int
    """

    initial: np.ndarray
    removed: np.ndarray
    criterion: np.ndarray
    total_cost: np.ndarray
    n_samples: int
    meta: dict = field(default_factory=dict)

    @property
    def max_segments(self) -> int:
        return len(self.initial) + 1

    @property
    def n_levels(self) -> int:
        return len(self.removed) + 1

    def cut(self, n_segments: int) -> np.ndarray:
        """Change points of the level with ``n_segments`` segments."""
        K0 = self.max_segments
        n_segments = int(np.clip(n_segments, K0 - len(self.removed), K0))
        k = K0 - n_segments
        gone = set(self.removed[:k].tolist())
        return np.array([c for c in self.initial if c not in gone], dtype=int)

    def segmentation(self, n_segments: int) -> Segmentation:
        cps = self.cut(n_segments)
        c = len(cps) + 1
        return Segmentation(cps, self.n_samples, cost=float(self.cost_curve()[c]), meta=dict(self.meta))

    def cost_curve(self) -> dict[int, float]:
        """Total cost as a function of the number of segments."""
        K0 = self.max_segments
        return {K0 - k: float(c) for k, c in enumerate(self.total_cost)}

    def persistence(self, normalize: bool = True, scale: str = "cost") -> dict[int, float]:
        """Lifetime of every initial change point in the merge hierarchy.

        With ``scale="cost"`` (default) a boundary is born at level 0 and dies
        at the merge cost at which it is removed -- the running maximum of the
        merge criterion, so that the levels form a filtration as in
        topological persistence. With ``scale="rank"`` the lifetime is the
        number of merges it survives. Boundaries that survive to the coarsest
        level get the maximum value; ``normalize`` divides by that maximum.
        Large values mark stable, important change points."""
        n_rem = len(self.removed)
        if scale == "rank":
            death = np.arange(n_rem, dtype=float)
            top = float(n_rem)
        elif scale == "cost":
            death = np.maximum.accumulate(np.asarray(self.criterion, dtype=float)) if n_rem else np.zeros(0)
            death = np.maximum(death, 0.0)
            top = float(death[-1]) * 1.0 + 1e-12 if n_rem else 1.0
        else:
            raise ValueError("scale must be 'cost' or 'rank'")
        life = {int(c): top for c in self.initial}
        for k, c in enumerate(self.removed):
            life[int(c)] = float(death[k])
        if normalize and top > 0:
            life = {c: v / top for c, v in life.items()}
        return life

    def rank(self) -> dict[int, int]:
        """Importance rank of every initial change point: the number of
        segments of the coarsest level that still contains it (2 for the most
        important boundary, which is the last one removed)."""
        K0 = self.max_segments
        lo = K0 - len(self.removed)
        r = {int(c): lo for c in self.initial}
        for k, c in enumerate(self.removed):
            r[int(c)] = K0 - k
        return r

    def levels(self, max_segments: int | None = None) -> list[np.ndarray]:
        """Change points of every level from 1 to ``max_segments`` segments."""
        top = self.max_segments if max_segments is None else min(max_segments, self.max_segments)
        lo = self.max_segments - len(self.removed)
        return [self.cut(c) for c in range(max(1, lo), top + 1)]


def _initial_points(T, min_size, initial_size):
    step = max(int(initial_size or min_size), int(min_size), 1)
    cps = list(range(step, T - step + 1, step))
    return cps


class BottomUp(BaseSegmenter):
    """Bottom-up segmentation by greedy merging of adjacent segments.

    The series is first cut into segments of ``initial_size`` samples; the
    pair of neighbours whose merging increases the total cost least is merged
    repeatedly. A heap with lazy invalidation makes a run
    :math:`O(T/s\\,\\log(T/s))` cost evaluations.

    Parameters
    ----------
    cost : str or cost object
        Cost function (see :mod:`mvtsa.segmentation.costs`).
    n_segments : int, optional
        Stop at this number of segments.
    penalty : float, optional
        Stop when the smallest cost increase exceeds ``penalty``.
    max_cost : float, optional
        Stop when the total cost would exceed ``max_cost``.
    min_size : int, optional
        Minimal segment length (default: the cost's own minimum).
    initial_size : int, optional
        Length of the initial segments (default ``min_size``).
    merge_criterion : {"increase", "merged"}
        ``"increase"``: :math:`cost(S_l\\cup S_r)-cost(S_l)-cost(S_r)`;
        ``"merged"``: :math:`cost(S_l\\cup S_r)` as in Algorithm 2.1 of Bankó
        (2015).
    cost_params : dict, optional
        Keyword arguments for a cost given by name.

    Attributes
    ----------
    tree_ : MergeTree
        The complete merge hierarchy (run until one segment remains when no
        stopping rule is given).
    """

    def __init__(self, cost="l2", n_segments: int | None = None, penalty: float | None = None,
                 max_cost: float | None = None, min_size: int | None = None, initial_size: int | None = None,
                 merge_criterion: str = "increase", cost_params: dict | None = None):
        self.cost = cost
        self.n_segments = n_segments
        self.penalty = penalty
        self.max_cost = max_cost
        self.min_size = min_size
        self.initial_size = initial_size
        self.merge_criterion = merge_criterion
        self.cost_params = cost_params

    def _segment(self, X):
        cost = get_cost(self.cost, **(self.cost_params or {})).fit(X)
        self.cost_ = cost
        T = X.shape[0]
        ms = max(self.min_size or 0, cost.min_size, 1)
        cps = _initial_points(T, ms, self.initial_size)
        bounds = [0, *cps, T]
        K = len(bounds) - 1
        # linked list over segment ids (segment i = [start[i], stop[i]))
        start = list(bounds[:-1])
        stop = list(bounds[1:])
        nxt = list(range(1, K)) + [-1]
        prv = [-1] + list(range(K - 1))
        seg_cost = [cost.error(start[i], stop[i]) for i in range(K)]
        version = [0] * K
        alive = [True] * K
        total = float(sum(seg_cost))

        def key(i):
            j = nxt[i]
            c = cost.error(start[i], stop[j])
            inc = c - seg_cost[i] - seg_cost[j]
            crit = inc if self.merge_criterion == "increase" else c
            return crit, inc, c

        heap = []
        for i in range(K - 1):
            crit, inc, c = key(i)
            heap.append((crit, i, version[i], version[i + 1], inc, c))
        heapq.heapify(heap)
        removed, crits, totals = [], [], [total]
        n_seg = K
        target = self.n_segments
        stop_at = 1
        if target is not None:
            stop_at = max(1, int(target))
        while heap and n_seg > stop_at:
            crit, i, vi, vj, inc, c = heapq.heappop(heap)
            j = nxt[i] if alive[i] else -1
            if not alive[i] or j < 0 or version[i] != vi or version[j] != vj:
                continue
            if self.penalty is not None and target is None and inc > self.penalty:
                break
            if self.max_cost is not None and total + inc > self.max_cost:
                break
            # merge j into i
            removed.append(start[j])
            crits.append(inc)
            total += inc
            totals.append(total)
            stop[i] = stop[j]
            seg_cost[i] = c
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] >= 0:
                prv[nxt[j]] = i
            version[i] += 1
            n_seg -= 1
            if nxt[i] >= 0:
                cr, inc2, c2 = key(i)
                heapq.heappush(heap, (cr, i, version[i], version[nxt[i]], inc2, c2))
            p = prv[i]
            if p >= 0:
                cr, inc2, c2 = key(p)
                heapq.heappush(heap, (cr, p, version[p], version[i], inc2, c2))
        tree = MergeTree(np.array(cps, dtype=int), np.array(removed, dtype=int), np.array(crits, float),
                         np.array(totals, float), T, meta={"method": "BottomUp", "cost": getattr(cost, "name", "")})
        self.tree_ = tree
        final = np.array(sorted(start[i] for i in range(K) if alive[i] and start[i] > 0), dtype=int)
        scores = np.array([crits[removed.index(c)] if c in removed else np.nan for c in final]) if len(final) else None
        return Segmentation(final, T, cost=total, scores=scores, meta={"method": "BottomUp"})

    def full_tree(self, X) -> MergeTree:
        """Run the merging down to one segment and return the hierarchy."""
        saved = (self.n_segments, self.penalty, self.max_cost)
        self.n_segments, self.penalty, self.max_cost = None, None, None
        try:
            self.fit(X)
        finally:
            self.n_segments, self.penalty, self.max_cost = saved
        return self.tree_


class TopDown(BaseSegmenter):
    """Binary segmentation: repeatedly split the segment whose best split
    reduces the total cost most.

    Parameters
    ----------
    cost, n_segments, penalty, min_size, cost_params
        As in :class:`BottomUp`.
    jump : int
        Candidate split points every ``jump`` samples.
    """

    def __init__(self, cost="l2", n_segments: int | None = None, penalty: float | None = None,
                 min_size: int | None = None, jump: int = 1, cost_params: dict | None = None):
        self.cost = cost
        self.n_segments = n_segments
        self.penalty = penalty
        self.min_size = min_size
        self.jump = jump
        self.cost_params = cost_params

    def _best_split(self, cost, a, b, ms):
        base = cost.error(a, b)
        best, best_t = -np.inf, None
        for t in range(a + ms, b - ms + 1, max(1, self.jump)):
            g = base - cost.error(a, t) - cost.error(t, b)
            if g > best:
                best, best_t = g, t
        return best, best_t

    def _segment(self, X):
        cost = get_cost(self.cost, **(self.cost_params or {})).fit(X)
        self.cost_ = cost
        T = X.shape[0]
        ms = max(self.min_size or 0, cost.min_size, 1)
        if self.n_segments is None and self.penalty is None:
            raise ValueError("give n_segments or penalty")
        segs = [(0, T)]
        cands = {(0, T): self._best_split(cost, 0, T, ms)}
        cps, gains = [], []
        while True:
            if self.n_segments is not None and len(segs) >= self.n_segments:
                break
            s, (g, t) = max(cands.items(), key=lambda kv: kv[1][0], default=((None, None), (-np.inf, None)))
            if t is None or not np.isfinite(g):
                break
            if self.penalty is not None and self.n_segments is None and g <= self.penalty:
                break
            segs.remove(s)
            del cands[s]
            a, b = s
            for part in ((a, t), (t, b)):
                segs.append(part)
                cands[part] = self._best_split(cost, *part, ms)
            cps.append(t)
            gains.append(g)
        order = np.argsort(cps)
        cps_arr = np.array(cps, int)[order]
        return Segmentation(cps_arr, T, cost=cost.sum_of_costs(cps_arr), scores=np.array(gains)[order],
                            meta={"method": "TopDown"})


class SlidingWindow(BaseSegmenter):
    """Grow each segment from its start until its cost exceeds ``max_error``
    (Keogh et al., 2001); suitable for streaming data.

    Parameters
    ----------
    cost : str or cost object
    max_error : float
        Bound of the cost of a segment.
    normalize : bool
        Compare the *mean* cost per sample with ``max_error``.
    """

    def __init__(self, cost="linear", max_error: float = 1.0, normalize: bool = False, min_size: int | None = None,
                 cost_params: dict | None = None):
        self.cost = cost
        self.max_error = max_error
        self.normalize = normalize
        self.min_size = min_size
        self.cost_params = cost_params

    def _segment(self, X):
        cost = get_cost(self.cost, **(self.cost_params or {})).fit(X)
        self.cost_ = cost
        T = X.shape[0]
        ms = max(self.min_size or 0, cost.min_size, 1)
        cps = []
        a = 0
        b = a + ms
        while b <= T:
            e = cost.error(a, b)
            if self.normalize:
                e /= b - a
            if e > self.max_error and b - a > ms:
                cps.append(b - 1)
                a = b - 1
                b = a + ms
                continue
            b += 1
        cps = [c for c in cps if ms <= c <= T - ms] if T > 2 * ms else []
        return Segmentation(cps, T, cost=cost.sum_of_costs(cps), meta={"method": "SlidingWindow"})


class SWAB(BaseSegmenter):
    """Sliding Window And Bottom-up (Keogh et al., 2001): bottom-up
    segmentation inside a moving buffer, emitting the leftmost segment.

    Parameters
    ----------
    cost, max_error, cost_params
        As in :class:`SlidingWindow`; ``max_error`` bounds every segment.
    buffer_size : int
        Number of samples in the buffer (about five to six segments).
    """

    def __init__(self, cost="linear", max_error: float = 1.0, buffer_size: int = 100, min_size: int | None = None,
                 cost_params: dict | None = None):
        self.cost = cost
        self.max_error = max_error
        self.buffer_size = buffer_size
        self.min_size = min_size
        self.cost_params = cost_params

    def _segment(self, X):
        cost = get_cost(self.cost, **(self.cost_params or {})).fit(X)
        self.cost_ = cost
        T = X.shape[0]
        ms = max(self.min_size or 0, cost.min_size, 2)
        cps = []
        a = 0
        while a < T:
            b = min(T, a + self.buffer_size)
            # bottom-up inside [a, b) until every merge would violate max_error
            pts = list(range(a + ms, b - ms + 1, ms))
            bounds = [a, *pts, b]
            merged = True
            while merged and len(bounds) > 2:
                merged = False
                best, bi = np.inf, None
                for i in range(len(bounds) - 2):
                    e = cost.error(bounds[i], bounds[i + 2])
                    if e < best:
                        best, bi = e, i
                if bi is not None and best <= self.max_error:
                    del bounds[bi + 1]
                    merged = True
            if b >= T or len(bounds) <= 2:
                cps.extend(bounds[1:-1])
                if b >= T:
                    break
                a = b
                continue
            cps.append(bounds[1])
            a = bounds[1]
        cps = sorted(set(c for c in cps if 0 < c < T))
        return Segmentation(cps, T, cost=cost.sum_of_costs(cps), meta={"method": "SWAB"})


class OptimalPartition(BaseSegmenter):
    """Exact minimization of the total cost for a fixed number of segments by
    dynamic programming over a grid of candidate change points.

    Complexity :math:`O(c\\,M^2)` cost evaluations with :math:`M = T/\\text{jump}`.
    """

    def __init__(self, cost="l2", n_segments: int = 2, min_size: int | None = None, jump: int = 5,
                 cost_params: dict | None = None):
        self.cost = cost
        self.n_segments = n_segments
        self.min_size = min_size
        self.jump = jump
        self.cost_params = cost_params

    def _segment(self, X):
        cost = get_cost(self.cost, **(self.cost_params or {})).fit(X)
        self.cost_ = cost
        T = X.shape[0]
        ms = max(self.min_size or 0, cost.min_size, 1)
        grid = [0] + [t for t in range(ms, T - ms + 1, max(1, self.jump))] + [T]
        grid = sorted(set(grid))
        M = len(grid)
        c = int(self.n_segments)
        E = np.full((M, M), np.inf)
        for i in range(M):
            for j in range(i + 1, M):
                if grid[j] - grid[i] >= ms:
                    E[i, j] = cost.error(grid[i], grid[j])
        D = np.full((c + 1, M), np.inf)
        P = np.zeros((c + 1, M), dtype=int)
        D[1] = E[0]
        for k in range(2, c + 1):
            for j in range(1, M):
                vals = D[k - 1, :j] + E[:j, j]
                i = int(np.argmin(vals))
                D[k, j], P[k, j] = vals[i], i
        cps, j = [], M - 1
        for k in range(c, 1, -1):
            i = P[k, j]
            cps.append(grid[i])
            j = i
        cps = sorted(cps)
        return Segmentation(cps, T, cost=float(D[c, M - 1]), meta={"method": "OptimalPartition"})


class PELT(BaseSegmenter):
    """Pruned Exact Linear Time search (Killick et al., 2012): minimizes
    :math:`\\sum_i cost(S_i)+\\beta\\,(c-1)` exactly, pruning candidates that
    can never be optimal.

    Parameters
    ----------
    penalty : float or "bic"
        Penalty :math:`\\beta` per change point.
    """

    def __init__(self, cost="l2", penalty="bic", min_size: int | None = None, jump: int = 1,
                 cost_params: dict | None = None):
        self.cost = cost
        self.penalty = penalty
        self.min_size = min_size
        self.jump = jump
        self.cost_params = cost_params

    def _segment(self, X):
        cost = get_cost(self.cost, **(self.cost_params or {})).fit(X)
        self.cost_ = cost
        T = X.shape[0]
        beta = bic_penalty(cost) if self.penalty == "bic" else float(self.penalty)
        self.penalty_ = beta
        ms = max(self.min_size or 0, cost.min_size, 1)
        jump = max(1, int(self.jump))
        grid = list(range(0, T, jump))
        if grid[-1] != T:
            grid.append(T)
        F = {0: -beta}
        last = {0: None}
        R = [0]
        for t in grid[1:]:
            best, arg = np.inf, None
            vals = {}
            for s in R:
                if t - s < ms:
                    continue
                v = F[s] + cost.error(s, t) + beta
                vals[s] = v
                if v < best:
                    best, arg = v, s
            if arg is None:
                F[t] = np.inf
                last[t] = None
            else:
                F[t], last[t] = best, arg
            R = [s for s in R if (s not in vals) or vals[s] - beta <= F[t]] + [t]
        cps, t = [], T
        while last.get(t) is not None and last[t] > 0:
            cps.append(last[t])
            t = last[t]
        cps = sorted(cps)
        return Segmentation(cps, T, cost=cost.sum_of_costs(cps), meta={"method": "PELT", "penalty": beta})


class WindowDiscrepancy(BaseSegmenter):
    """Sliding two-window discrepancy :math:`d(t)=cost(t-w,t+w)-cost(t-w,t)-cost(t,t+w)`
    and peak picking (Truong, Oudre and Vayatis, 2020).

    Parameters
    ----------
    width : int
        Half-width ``w`` of the window.
    n_segments : int, optional
        Keep the ``n_segments - 1`` highest peaks; otherwise peaks above
        ``penalty`` are kept.
    """

    def __init__(self, cost="l2", width: int = 50, n_segments: int | None = None, penalty: float | None = None,
                 cost_params: dict | None = None):
        self.cost = cost
        self.width = width
        self.n_segments = n_segments
        self.penalty = penalty
        self.cost_params = cost_params

    def profile(self, X) -> np.ndarray:
        cost = get_cost(self.cost, **(self.cost_params or {})).fit(X)
        self.cost_ = cost
        T = len(cost.X_)
        w = int(self.width)
        d = np.zeros(T)
        for t in range(w, T - w):
            d[t] = cost.error(t - w, t + w) - cost.error(t - w, t) - cost.error(t, t + w)
        self.profile_ = d
        return d

    def _segment(self, X):
        d = self.profile(X)
        T = len(d)
        peaks, _ = find_peaks(d, distance=max(1, self.width))
        if self.n_segments is not None:
            peaks = peaks[np.argsort(d[peaks])[::-1][: max(0, self.n_segments - 1)]]
        elif self.penalty is not None:
            peaks = peaks[d[peaks] > self.penalty]
        else:
            peaks = peaks[d[peaks] > bic_penalty(self.cost_)]
        cps = np.sort(peaks)
        return Segmentation(cps, T, scores=d[cps], cost=self.cost_.sum_of_costs(cps), meta={"method": "WindowDiscrepancy"})

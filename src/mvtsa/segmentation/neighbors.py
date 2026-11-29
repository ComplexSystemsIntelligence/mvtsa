"""Similarity-driven bottom-up merging.

Cost-based bottom-up segmentation merges the neighbours whose union is
cheapest. Many homogeneity criteria, however, are *comparisons of two
adjacent segments* rather than costs of one segment: the angle between
their PCA or Fisher-information subspaces (Dobos and Abonyi, 2012, 2013),
the cross-validated accuracy of a classifier that tries to tell them apart,
the loss of a model fitted on one and applied to the other.
:class:`NeighborMergeSegmenter` merges, repeatedly, the pair of adjacent
segments with the smallest dissimilarity.

:class:`GraphBottomUp` generalizes bottom-up merging from the chain of time
samples to any adjacency graph (sensor networks, spatial grids, meshes):
the regions are grown by merging adjacent regions in order of increasing
cost, so that the result is a hierarchy of connected regions.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable

import numpy as np

from .._base import BaseSegmenter, Segmentation, as_series
from .search import MergeTree, _initial_points

__all__ = ["NeighborMergeSegmenter", "GraphBottomUp"]


class NeighborMergeSegmenter(BaseSegmenter):
    """Bottom-up merging of adjacent segments by a pairwise dissimilarity.

    Parameters
    ----------
    dissimilarity : callable
        ``dissimilarity(X, (a, b), (b, c)) -> float``: how different the
        adjacent segments ``X[a:b]`` and ``X[b:c]`` are (0 = identical).
    n_segments : int, optional
        Stop at this number of segments.
    threshold : float, optional
        Stop when the smallest dissimilarity exceeds ``threshold``.
    initial_size : int
        Length of the initial segments.
    name : str
        Name stored in the result.

    Attributes
    ----------
    tree_ : MergeTree
        Merge hierarchy; ``criterion`` holds the dissimilarity of each merge
        and ``total_cost`` its running sum.
    """

    def __init__(self, dissimilarity: Callable, n_segments: int | None = None, threshold: float | None = None,
                 initial_size: int = 20, name: str = "NeighborMerge"):
        self.dissimilarity = dissimilarity
        self.n_segments = n_segments
        self.threshold = threshold
        self.initial_size = initial_size
        self.name = name

    def _segment(self, X):
        T = X.shape[0]
        cps = _initial_points(T, self.initial_size, self.initial_size)
        b = [0, *cps, T]
        K = len(b) - 1
        start, stop = list(b[:-1]), list(b[1:])
        nxt = list(range(1, K)) + [-1]
        prv = [-1] + list(range(K - 1))
        version = [0] * K
        alive = [True] * K
        diss = self.dissimilarity

        def d(i):
            j = nxt[i]
            return float(diss(X, (start[i], stop[i]), (start[j], stop[j])))

        heap = [(d(i), i, 0, 0) for i in range(K - 1)]
        heapq.heapify(heap)
        removed, crits, totals = [], [], [0.0]
        n_seg = K
        stop_at = max(1, int(self.n_segments)) if self.n_segments is not None else 1
        while heap and n_seg > stop_at:
            v, i, vi, vj = heapq.heappop(heap)
            j = nxt[i] if alive[i] else -1
            if not alive[i] or j < 0 or version[i] != vi or version[j] != vj:
                continue
            if self.threshold is not None and self.n_segments is None and v > self.threshold:
                break
            removed.append(start[j])
            crits.append(v)
            totals.append(totals[-1] + v)
            stop[i] = stop[j]
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] >= 0:
                prv[nxt[j]] = i
            version[i] += 1
            n_seg -= 1
            if nxt[i] >= 0:
                heapq.heappush(heap, (d(i), i, version[i], version[nxt[i]]))
            p = prv[i]
            if p >= 0:
                heapq.heappush(heap, (d(p), p, version[p], version[i]))
        self.tree_ = MergeTree(np.array(cps, int), np.array(removed, int), np.array(crits), np.array(totals), T,
                               meta={"method": self.name})
        final = sorted(start[i] for i in range(K) if alive[i] and start[i] > 0)
        scores = []
        for c in final:
            # dissimilarity of the two final segments around c
            k = final.index(c)
            a = final[k - 1] if k > 0 else 0
            e = final[k + 1] if k + 1 < len(final) else T
            scores.append(float(diss(X, (a, c), (c, e))))
        return Segmentation(final, T, scores=np.array(scores) if scores else None, meta={"method": self.name})


class GraphBottomUp:
    """Bottom-up merging of connected regions of a graph.

    Every node carries a feature vector; regions are merged along graph
    edges, always taking the adjacent pair whose union increases the
    within-region sum of squares least (Ward's criterion restricted to
    adjacent regions). On a path graph it reduces to bottom-up segmentation
    with the L2 cost; on a sensor network, a spatial grid or a mesh it gives
    contiguous regions.

    Parameters
    ----------
    n_regions : int
        Number of regions to keep.

    Examples
    --------
    >>> import networkx as nx
    >>> G = nx.path_graph(6)
    >>> F = np.array([0, 0, 0, 5, 5, 5.0])
    >>> GraphBottomUp(2).fit(G, F).labels_.tolist()
    [0, 0, 0, 1, 1, 1]
    """

    def __init__(self, n_regions: int = 2):
        self.n_regions = n_regions

    def fit(self, G, features):
        nodes = list(G.nodes())
        index = {v: i for i, v in enumerate(nodes)}
        F = as_series(features) if not isinstance(features, dict) else as_series([features[v] for v in nodes])
        N = len(nodes)
        cnt = np.ones(N)
        s1 = F.copy()
        s2 = (F**2).sum(1)
        parent = list(range(N))
        adj = {i: set() for i in range(N)}
        for u, v in G.edges():
            iu, iv = index[u], index[v]
            if iu != iv:
                adj[iu].add(iv)
                adj[iv].add(iu)

        def sse(i):
            return float(s2[i] - (s1[i] @ s1[i]) / cnt[i])

        def inc(i, j):
            n = cnt[i] + cnt[j]
            m = s1[i] + s1[j]
            return float(s2[i] + s2[j] - m @ m / n) - sse(i) - sse(j)

        ver = [0] * N
        heap = [(inc(i, j), i, j, 0, 0) for i in adj for j in adj[i] if i < j]
        heapq.heapify(heap)
        n_reg = N
        alive = [True] * N
        history = []
        while heap and n_reg > self.n_regions:
            v, i, j, vi, vj = heapq.heappop(heap)
            if not (alive[i] and alive[j]) or ver[i] != vi or ver[j] != vj:
                continue
            cnt[i] += cnt[j]
            s1[i] += s1[j]
            s2[i] += s2[j]
            alive[j] = False
            parent[j] = i
            adj[i] |= adj[j]
            adj[i] -= {i, j}
            for k in adj[j]:
                if k != i:
                    adj[k].discard(j)
                    adj[k].add(i)
            ver[i] += 1
            n_reg -= 1
            history.append((nodes[i], nodes[j], v))
            for k in adj[i]:
                a, b = (i, k) if i < k else (k, i)
                heapq.heappush(heap, (inc(a, b), a, b, ver[a], ver[b]))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        roots = [root(i) for i in range(N)]
        uniq = {r: k for k, r in enumerate(dict.fromkeys(roots))}
        self.labels_ = np.array([uniq[r] for r in roots])
        self.history_ = history
        self.nodes_ = nodes
        return self

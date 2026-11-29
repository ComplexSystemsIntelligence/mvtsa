"""Explaining segmentations and states.

A change point is useful when the analyst understands *what* changed.
The functions below attribute changes to variables and describe segments
and states in tables and rules:

* :func:`boundary_contributions` -- contribution of every variable to the
  change at every boundary: standardized mean shift, change of variance,
  change of the correlation structure (the contribution-plot idea of
  multivariate statistical process control applied to segmentation);
* :func:`describe_segments` -- per-segment statistics and local PCA summary;
* :func:`explain_states` -- a shallow decision tree that separates the
  states by the variables, turned into readable rules (the decision-tree
  analysis of operating regimes of Varga, Szeifert, Réti and Abonyi, 2007);
* :func:`transition_graph` -- the regime transition network (states as
  nodes, observed transitions as edges, with durations).
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from ._base import Segmentation, as_series

__all__ = ["boundary_contributions", "describe_segments", "explain_states", "transition_graph"]


def boundary_contributions(X, segmentation: Segmentation, kind: str = "mean", names=None, window: int | None = None):
    """Contribution of the variables to every change.

    Parameters
    ----------
    kind : {"mean", "variance", "correlation", "all"}
        ``"mean"``: :math:`\\lvert\\bar x_{right}-\\bar x_{left}\\rvert/s` per
        variable; ``"variance"``: :math:`\\lvert\\log(s_{right}^2/s_{left}^2)\\rvert`;
        ``"correlation"``: the row norms of the difference of the correlation
        matrices; ``"all"``: the three normalized to unit sum and added.
    window : int, optional
        Compare only ``window`` samples on each side of the boundary
        (default: the whole adjacent segments).

    Returns
    -------
    pandas.DataFrame
        One row per change point, one column per variable (rows sum to 1).
    """
    import pandas as pd

    A = as_series(X)
    n = A.shape[1]
    nm = [f"x{j}" for j in range(n)] if names is None else list(names)
    sd = np.where(A.std(0) < 1e-12, 1.0, A.std(0))
    b = segmentation.bounds
    rows = []
    for k, c in enumerate(segmentation.change_points):
        lo, hi = b[k], b[k + 2]
        if window:
            lo, hi = max(lo, c - window), min(hi, c + window)
        L, R = A[lo:c], A[c:hi]
        parts = {}
        if kind in ("mean", "all"):
            parts["mean"] = np.abs(R.mean(0) - L.mean(0)) / sd
        if kind in ("variance", "all"):
            parts["variance"] = np.abs(np.log((R.var(0) + 1e-12) / (L.var(0) + 1e-12)))
        if kind in ("correlation", "all"):
            if len(L) > 2 and len(R) > 2 and n > 1:
                parts["correlation"] = np.linalg.norm(np.nan_to_num(np.corrcoef(R.T) - np.corrcoef(L.T)), axis=1)
            else:
                parts["correlation"] = np.zeros(n)
        tot = np.zeros(n)
        for v in parts.values():
            s = v.sum()
            tot += v / s if s > 0 else v
        tot = tot / tot.sum() if tot.sum() > 0 else tot
        rows.append({"change_point": int(c), **dict(zip(nm, tot, strict=True))})
    return pd.DataFrame(rows).set_index("change_point") if rows else pd.DataFrame(columns=nm)


def describe_segments(X, segmentation: Segmentation, names=None, n_components: int = 2):
    """Per-segment table: start, stop, length, state, means, standard
    deviations, slopes and the variance explained by the first principal
    components of the segment."""
    import pandas as pd

    A = as_series(X)
    nm = [f"x{j}" for j in range(A.shape[1])] if names is None else list(names)
    rows = []
    for i, (a, b) in enumerate(segmentation.segments):
        S = A[a:b]
        r = {"segment": i, "start": a, "stop": b, "length": b - a}
        if segmentation.labels is not None:
            r["state"] = int(segmentation.labels[i])
        t = np.arange(b - a)
        for j, c in enumerate(nm):
            r[f"mean_{c}"] = float(S[:, j].mean())
            r[f"std_{c}"] = float(S[:, j].std())
            r[f"slope_{c}"] = float(np.polyfit(t, S[:, j], 1)[0]) if b - a > 1 else 0.0
        if A.shape[1] > 1 and b - a > A.shape[1]:
            lam = np.clip(np.linalg.eigvalsh(np.cov(S.T))[::-1], 0, None)
            r["explained_pc"] = float(lam[:n_components].sum() / lam.sum()) if lam.sum() > 0 else 1.0
        rows.append(r)
    return pd.DataFrame(rows)


def explain_states(X, labels, names=None, max_depth: int = 3, min_samples_leaf: int = 10) -> dict:
    """Decision-tree explanation of state labels.

    Parameters
    ----------
    labels : per-sample state labels (or a Segmentation with state labels)

    Returns
    -------
    dict with ``tree`` (the fitted classifier), ``accuracy`` (training
    accuracy), ``rules`` (text) and ``importances`` (pandas Series).
    """
    import pandas as pd
    from sklearn.tree import DecisionTreeClassifier, export_text

    A = as_series(X)
    lab = labels.to_labels(states=True) if isinstance(labels, Segmentation) else np.asarray(labels)
    nm = [f"x{j}" for j in range(A.shape[1])] if names is None else list(names)
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=0).fit(A, lab)
    return {"tree": tree, "accuracy": float(tree.score(A, lab)), "rules": export_text(tree, feature_names=nm),
            "importances": pd.Series(tree.feature_importances_, index=nm).sort_values(ascending=False)}


def transition_graph(segmentation: Segmentation, sampling_period: float = 1.0) -> nx.DiGraph:
    """Regime transition network of a state-labelled segmentation.

    Node attributes: ``visits``, ``total_duration``, ``mean_duration``;
    edge attributes: ``count``, ``probability`` (transition probability from
    the source state)."""
    if segmentation.labels is None:
        raise ValueError("the segmentation has no state labels")
    G = nx.DiGraph()
    lens = segmentation.lengths * sampling_period
    for s, L in zip(segmentation.labels, lens, strict=True):
        s = int(s)
        if s in G:
            G.nodes[s]["visits"] += 1
            G.nodes[s]["total_duration"] += float(L)
        else:
            G.add_node(s, visits=1, total_duration=float(L))
    for v in G.nodes:
        G.nodes[v]["mean_duration"] = G.nodes[v]["total_duration"] / G.nodes[v]["visits"]
    for a, b in zip(segmentation.labels[:-1], segmentation.labels[1:], strict=True):
        a, b = int(a), int(b)
        if G.has_edge(a, b):
            G.edges[a, b]["count"] += 1
        else:
            G.add_edge(a, b, count=1)
    for a in G.nodes:
        out = sum(G.edges[a, b]["count"] for b in G.successors(a))
        for b in G.successors(a):
            G.edges[a, b]["probability"] = G.edges[a, b]["count"] / out
    return G

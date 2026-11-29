"""Figures of the segmentation process: cost curves, the segmentogram,
boundary agreement, PCA monitoring statistics, segment models, change
contributions and regime transition graphs."""

from __future__ import annotations

import networkx as nx
import numpy as np
from matplotlib import pyplot as plt

from .._base import as_series
from ._style import BRAND, BRAND_SEQ, GRAY, INK, ax_or_new, color, despine

__all__ = ["plot_cost_curve", "plot_segmentogram", "plot_boundary_agreement", "plot_pca_statistics",
           "plot_segment_loadings", "plot_contributions", "plot_transition_graph"]


def plot_cost_curve(curve: dict, rr: dict | None = None, selected: int | None = None, ax=None):
    """Total cost against the number of segments, with the relative
    reduction rate :math:`RR(c)` as bars on a second axis (Bankó, 2015,
    Figures 3.3 and 3.6). Returns the Axes."""
    from ..segmentation.selection import relative_reduction

    ax = ax_or_new(ax, (5.2, 3.2))
    ks = sorted(curve)
    ax.plot(ks, [curve[k] for k in ks], "o-", color=BRAND, ms=3.5, lw=1.4)
    ax.set_xlabel("number of segments $c$")
    ax.set_ylabel("total cost", color=BRAND)
    rr = relative_reduction(curve) if rr is None else rr
    ax2 = ax.twinx()
    ax2.bar(list(rr), list(rr.values()), color="#D55E00", alpha=0.35, width=0.6)
    ax2.set_ylabel("relative reduction $RR(c)$", color="#D55E00")
    if selected is not None:
        ax.axvline(selected, color=INK, ls="--", lw=1)
    for s in ("top",):
        ax.spines[s].set_visible(False)
        ax2.spines[s].set_visible(False)
    return ax


def plot_segmentogram(tree, max_segments: int = 15, ax=None, show_persistence: bool = True):
    """Segmentogram: every level of a bottom-up merge hierarchy as one row
    (top: one segment, bottom: ``max_segments``), segments drawn as
    alternating bands, change points as ticks coloured by their persistence.
    Stable boundaries appear as long vertical lines through many levels.
    Returns the Figure."""
    levels = tree.levels(max_segments)
    pers = tree.persistence()
    T = tree.n_samples
    fig, axes = plt.subplots(1, 2 if show_persistence else 1, figsize=(7.4, 3.4), squeeze=False,
                             gridspec_kw={"width_ratios": [5, 1]} if show_persistence else None)
    ax = axes[0, 0]
    for cps in levels:
        c = len(cps) + 1
        b = np.r_[0, cps, T]
        for i in range(len(b) - 1):
            ax.barh(c, b[i + 1] - b[i], left=b[i], height=0.92, color=["#E3ECF5", "#C9DAEC"][i % 2], lw=0)
        for cp in cps:
            ax.plot([cp, cp], [c - 0.46, c + 0.46], color=BRAND_SEQ(0.35 + 0.65 * pers.get(int(cp), 0)), lw=1.6)
    cs = [len(cps) + 1 for cps in levels]
    ax.set_ylim(max(cs) + 0.6, min(cs) - 0.6)
    ax.set_xlim(0, T)
    ax.set_xlabel("time")
    ax.set_ylabel("number of segments")
    despine(ax)
    if show_persistence:
        a2 = axes[0, 1]
        items = sorted(pers.items(), key=lambda kv: -kv[1])[: max_segments - 1]
        a2.barh(range(len(items)), [v for _, v in items], color=BRAND, height=0.7)
        a2.set_yticks(range(len(items)))
        a2.set_yticklabels([str(k) for k, _ in items], fontsize=7)
        a2.invert_yaxis()
        a2.set_xlabel("persistence", fontsize=8)
        a2.set_xlim(0, 1)
        despine(a2)
    fig.tight_layout()
    return fig


def plot_boundary_agreement(agreement, members=None, consensus=None, ax=None, names=None):
    """Consensus segmentation: the change points of every member (one row
    each) above the boundary agreement profile. Returns the Figure."""
    T = len(agreement)
    m = len(members or [])
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 1.4 + 0.25 * m + 1.6), sharex=True,
                             gridspec_kw={"height_ratios": [max(m, 1) * 0.25 + 0.4, 1.6]})
    a1, a2 = axes
    for i, s in enumerate(members or []):
        cps = getattr(s, "change_points", s)
        a1.plot(cps, np.full(len(cps), i), "|", color=color(i), ms=10, mew=2)
    a1.set_yticks(range(m))
    a1.set_yticklabels(names or [getattr(s, "meta", {}).get("method", f"m{i}") for i, s in enumerate(members or [])],
                       fontsize=7)
    a1.invert_yaxis()
    despine(a1)
    a2.fill_between(np.arange(T), agreement, color=BRAND, alpha=0.25, lw=0)
    a2.plot(agreement, color=BRAND, lw=1.2)
    for c in np.ravel(getattr(consensus, "change_points", consensus)) if consensus is not None else []:
        a2.axvline(c, color="#D55E00", lw=1.2)
        a1.axvline(c, color="#D55E00", lw=0.8, alpha=0.6)
    a2.set_ylim(0, 1.05)
    a2.set_ylabel("agreement")
    a2.set_xlabel("time")
    despine(a2)
    fig.tight_layout(h_pad=0.2)
    return fig


def plot_pca_statistics(X, model, alpha: float = 0.01, segmentation=None):
    """Hotelling :math:`T^2` and :math:`Q` of a PCA model along the series
    with their control limits. Returns the Figure."""
    A = as_series(X)
    t2, q = model.t2_statistic(A), model.q_statistic(A)
    lt, lq = model.control_limits(alpha)
    off = model.lags
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.6), sharex=True)
    for a, v, lim, lab in ((axes[0], t2, lt, "$T^2$"), (axes[1], q, lq, "$Q$")):
        t = np.arange(off, off + len(v))
        a.plot(t, v, color=BRAND, lw=0.9)
        a.axhline(lim, color="#D55E00", ls="--", lw=1)
        a.set_ylabel(lab)
        a.set_yscale("log")
        if segmentation is not None:
            for c in segmentation.change_points:
                a.axvline(c, color=GRAY, lw=1)
        despine(a)
    axes[1].set_xlabel("time")
    fig.tight_layout(h_pad=0.3)
    return fig


def plot_segment_loadings(X, segmentation, names=None, component: int = 0, ax=None):
    """Heatmap of the loadings of one principal component of every segment
    (rows: variables, columns: segments): how the correlation structure
    changes from segment to segment. Signs are aligned to the first segment.
    Returns the Axes."""
    from ..segmentation.states import segment_descriptors

    desc = segment_descriptors(X, segmentation, "pca", n_components=component + 1)
    L = np.array([d[1][:, component] for d in desc]).T
    for j in range(1, L.shape[1]):
        if L[:, j] @ L[:, 0] < 0:
            L[:, j] = -L[:, j]
    ax = ax_or_new(ax, (6.0, 0.4 * L.shape[0] + 1.2))
    im = ax.imshow(L, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(range(L.shape[0]))
    ax.set_yticklabels(names or [f"x{j}" for j in range(L.shape[0])], fontsize=8)
    ax.set_xticks(range(L.shape[1]))
    ax.set_xticklabels([f"S{i + 1}" for i in range(L.shape[1])], fontsize=8)
    ax.set_xlabel(f"segment (loadings of PC{component + 1})")
    plt.colorbar(im, ax=ax, pad=0.01)
    return ax


def plot_contributions(contributions, ax=None):
    """Stacked bars of the variable contributions to every change point
    (output of :func:`mvtsa.explain.boundary_contributions`). Returns the Axes."""
    ax = ax_or_new(ax, (6.0, 3.0))
    df = contributions
    bottom = np.zeros(len(df))
    for j, col in enumerate(df.columns):
        ax.bar(range(len(df)), df[col].to_numpy(), bottom=bottom, color=color(j), label=col, width=0.7)
        bottom += df[col].to_numpy()
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels([str(i) for i in df.index], fontsize=8)
    ax.set_xlabel("change point")
    ax.set_ylabel("contribution")
    ax.legend(fontsize=7, frameon=False, ncol=min(6, len(df.columns)), loc="upper center",
              bbox_to_anchor=(0.5, 1.18))
    despine(ax)
    return ax


def plot_transition_graph(G, ax=None, names=None):
    """Regime transition network (:func:`mvtsa.explain.transition_graph`):
    node size = total duration, edge width = transition probability.
    Returns the Axes."""
    ax = ax_or_new(ax, (4.6, 4.0))
    pos = nx.circular_layout(G)
    dur = np.array([G.nodes[v]["total_duration"] for v in G.nodes])
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[color(v) for v in G.nodes],
                           node_size=300 + 2200 * dur / dur.max())
    nx.draw_networkx_labels(G, pos, ax=ax, labels={v: (names[v] if names else str(v)) for v in G.nodes},
                            font_color="white", font_weight="bold")
    w = [0.8 + 4 * G.edges[e]["probability"] for e in G.edges]
    nx.draw_networkx_edges(G, pos, ax=ax, width=w, edge_color=GRAY, arrows=True, arrowsize=14,
                           connectionstyle="arc3,rad=0.15", node_size=900)
    ax.set_axis_off()
    return ax

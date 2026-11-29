"""Figures of evaluations: critical difference diagrams, precision--recall
curves, metric heatmaps and stability profiles, and a one-page dashboard."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from .._base import as_series
from ._style import BRAND, BRAND_SEQ, GRAY, INK, ax_or_new, color, despine

__all__ = ["plot_critical_difference", "plot_precision_recall", "plot_metric_heatmap", "plot_stability",
           "segmentation_dashboard"]


def plot_critical_difference(ranks, cd: float, ax=None, title: str | None = None):
    """Critical difference diagram (Demšar, 2006): methods on the average
    rank axis, with bars joining methods whose ranks differ by less than the
    critical difference. ``ranks`` is a pandas Series (method -> rank).
    Returns the Axes."""
    r = ranks.sort_values()
    k = len(r)
    ax = ax_or_new(ax, (6.4, 0.45 * k + 1.2))
    lo, hi = 1, max(k, 2)
    ax.hlines(0, lo, hi, color=INK, lw=1)
    for t in range(lo, hi + 1):
        ax.vlines(t, -0.05, 0.05, color=INK, lw=1)
        ax.text(t, 0.12, str(t), ha="center", fontsize=8)
    half = (k + 1) // 2
    for i, (m, v) in enumerate(r.items()):
        y = -0.35 - 0.3 * (i if i < half else k - 1 - i)
        xt = lo - 0.2 if i < half else hi + 0.2
        ax.plot([v, v, xt], [0, y, y], color=color(i), lw=1)
        ax.text(xt + (-0.05 if i < half else 0.05), y, f"{m} ({v:.2f})", ha="right" if i < half else "left",
                va="center", fontsize=8)
    # cliques of non-significant differences
    vals = r.to_numpy()
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in cliques):
            cliques.append((i, j))
    for n, (i, j) in enumerate(cliques):
        y = -0.15 - 0.08 * n
        ax.hlines(y, vals[i] - 0.03, vals[j] + 0.03, color=INK, lw=3)
    ax.hlines(0.35, lo, lo + cd, color=BRAND, lw=2)
    ax.text(lo + cd / 2, 0.42, f"CD = {cd:.2f}", ha="center", fontsize=8, color=BRAND)
    ax.set_xlim(lo - 2.2, hi + 2.2)
    ax.set_ylim(-0.35 - 0.3 * half - 0.2, 0.6)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def plot_precision_recall(curves: dict, ax=None):
    """Precision against recall levels for several measures (Bankó, 2015,
    Figures 3.4--3.9); ``curves`` maps names to the output of
    :func:`~mvtsa.evaluation.precision_recall_curve_knn`. Returns the Axes."""
    ax = ax_or_new(ax, (4.8, 3.6))
    for k, (name, p) in enumerate(curves.items()):
        r = np.arange(1, len(p) + 1) / len(p)
        ax.plot(r, p, "o-", color=color(k), ms=3, lw=1.4, label=name)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=8)
    despine(ax)
    return ax


def plot_metric_heatmap(table, ax=None, fmt: str = "{:.2f}", cmap=None):
    """Heatmap of a data set x method table (e.g. ``Benchmark.pivot``) with
    the values printed. Returns the Axes."""
    T = table
    ax = ax_or_new(ax, (0.9 * T.shape[1] + 2.0, 0.42 * T.shape[0] + 1.2))
    im = ax.imshow(T.to_numpy(float), cmap=cmap or BRAND_SEQ, aspect="auto")
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            v = T.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7,
                        color="white" if v > np.nanmean(T.to_numpy(float)) else INK)
    ax.set_xticks(range(T.shape[1]))
    ax.set_xticklabels(T.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(T.shape[0]))
    ax.set_yticklabels(T.index, fontsize=8)
    plt.colorbar(im, ax=ax, pad=0.01)
    return ax


def plot_stability(result: dict, X=None, ax=None):
    """Boundary frequency under perturbations
    (:func:`~mvtsa.evaluation.segmentation_stability`) with the reference
    change points and their support. Returns the Axes."""
    ax = ax_or_new(ax, (7.0, 2.4))
    f = result["frequency"]
    ax.fill_between(np.arange(len(f)), f, color=BRAND, alpha=0.25, lw=0)
    ax.plot(f, color=BRAND, lw=1.1)
    for c, s in zip(result["reference"].change_points, result["support"], strict=True):
        ax.axvline(c, color="#D55E00", lw=1)
        ax.text(c, 1.03, f"{s:.2f}", ha="center", fontsize=7, color="#D55E00")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("boundary frequency")
    ax.set_xlabel("time")
    ax.set_title(f"stability = {result['stability']:.2f}", fontsize=9, loc="left")
    despine(ax)
    return ax


def segmentation_dashboard(X, segmentation, names=None, truth=None, tree=None, contributions=None):
    """One-page summary of a segmentation: the segmented series, the state
    timeline, the cost curve (if a merge tree is given) and the variable
    contributions to the changes. Returns the Figure."""
    from ..explain import boundary_contributions
    from .segmentation import plot_contributions, plot_cost_curve
    from .series import plot_segmentation, plot_states

    A = as_series(X)
    fig = plt.figure(figsize=(9.0, 6.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[2.2, 0.5, 1.8], hspace=0.6, wspace=0.6)
    a1 = fig.add_subplot(gs[0, :])
    plot_segmentation(A, segmentation, names=names, truth=truth, ax=a1, stacked=False)
    a2 = fig.add_subplot(gs[1, :], sharex=a1)
    plot_states(segmentation, ax=a2)
    a3 = fig.add_subplot(gs[2, 0])
    if tree is not None:
        plot_cost_curve({c: v for c, v in tree.cost_curve().items() if c <= 15}, ax=a3,
                        selected=segmentation.n_segments)
    else:
        a3.bar(range(segmentation.n_segments), segmentation.lengths, color=[color(k) for k in range(segmentation.n_segments)])
        a3.set_xlabel("segment")
        a3.set_ylabel("length")
        despine(a3)
    a4 = fig.add_subplot(gs[2, 1])
    if len(segmentation.change_points):
        con = boundary_contributions(A, segmentation, "all", names) if contributions is None else contributions
        plot_contributions(con, ax=a4)
    else:
        a4.text(0.5, 0.5, "no change points", ha="center", color=GRAY)
        a4.set_axis_off()
    return fig

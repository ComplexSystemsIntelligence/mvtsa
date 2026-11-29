"""Figures of alignments: warping paths on the cost matrix, connected
series, soft alignment uncertainty, warping functions, segment-level
(CBDTW) alignments and DTW averages."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from .._base import as_series
from ._style import BRAND, BRAND_SEQ, GRAY, INK, ax_or_new, color, despine

__all__ = ["plot_alignment", "plot_cost_matrix", "plot_alignment_uncertainty", "plot_warping_function",
           "plot_segment_alignment", "plot_average"]


def plot_alignment(x, y, path, ax=None, offset: float | None = None, every: int = 1, channel: int = 0):
    """The two series (``y`` shifted down by ``offset``) with grey lines
    joining the aligned samples (Bankó, 2015, Figure 2.6). Returns the Axes."""
    X, Y = as_series(x)[:, channel], as_series(y)[:, channel]
    ax = ax_or_new(ax, (7.0, 3.0))
    off = (max(X.max(), Y.max()) - min(X.min(), Y.min())) * 1.2 if offset is None else offset
    for i, j in np.asarray(path)[::every]:
        ax.plot([i, j], [X[i], Y[j] - off], color=GRAY, lw=0.5, alpha=0.7)
    ax.plot(X, color=color(0), lw=1.6, label="x")
    ax.plot(Y - off, color=color(1), lw=1.6, label="y")
    ax.set_yticks([])
    ax.set_xlabel("time")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    despine(ax, keep=("bottom",))
    return ax


def plot_cost_matrix(x, y, path=None, cost=None, window_mask=None, channel: int = 0, log: bool = False):
    """Local (or accumulated) cost matrix with the optimal warping path and
    the two series along the axes. Returns the Figure."""
    from ..warping.dtw import local_cost_matrix

    X, Y = as_series(x), as_series(y)
    C = local_cost_matrix(X, Y) if cost is None else np.asarray(cost)
    fig = plt.figure(figsize=(5.4, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 5], height_ratios=[5, 1], wspace=0.03, hspace=0.03)
    am = fig.add_subplot(gs[0, 1])
    ay = fig.add_subplot(gs[0, 0], sharey=am)
    ax_ = fig.add_subplot(gs[1, 1], sharex=am)
    show = np.log1p(C) if log else C
    if window_mask is not None:
        show = np.where(window_mask, show, np.nan)
    am.imshow(show, origin="lower", cmap=BRAND_SEQ, aspect="auto")
    if path is not None:
        P = np.asarray(path)
        am.plot(P[:, 1], P[:, 0], color="#D55E00", lw=1.8)
    am.set_xticks([])
    am.set_yticks([])
    ay.plot(X[:, channel], np.arange(len(X)), color=color(0), lw=1.2)
    ay.invert_xaxis()
    ay.set_xticks([])
    ay.set_ylabel("x")
    ax_.plot(np.arange(len(Y)), Y[:, channel], color=color(1), lw=1.2)
    ax_.set_yticks([])
    ax_.set_xlabel("y")
    for a in (ay, ax_):
        despine(a, keep=())
    return fig


def plot_alignment_uncertainty(E, path=None, ax=None):
    """Expected alignment matrix of soft-DTW (probability that two samples
    are aligned) with the hard DTW path on top. Returns the Axes."""
    ax = ax_or_new(ax, (4.6, 4.2))
    im = ax.imshow(E, origin="lower", cmap=BRAND_SEQ, aspect="auto", vmin=0, vmax=max(1e-12, np.max(E)))
    if path is not None:
        P = np.asarray(path)
        ax.plot(P[:, 1], P[:, 0], color="#D55E00", lw=1.0, ls="--")
    ax.set_xlabel("index in y")
    ax.set_ylabel("index in x")
    plt.colorbar(im, ax=ax, label="alignment probability", pad=0.01)
    return ax


def plot_warping_function(paths, labels=None, ax=None):
    """Warping functions of one or several paths, normalized to [0, 1],
    against the diagonal. Returns the Axes."""
    ax = ax_or_new(ax, (4.0, 4.0))
    ps = paths if isinstance(paths, list | tuple) else [paths]
    for k, P in enumerate(ps):
        P = np.asarray(P)
        ax.plot(P[:, 0] / P[:, 0].max(), P[:, 1] / P[:, 1].max(), color=color(k), lw=1.4,
                label=labels[k] if labels else None)
    ax.plot([0, 1], [0, 1], color=GRAY, ls=":", lw=1)
    ax.set_xlabel("time of x (normalized)")
    ax.set_ylabel("time of y (normalized)")
    ax.set_aspect("equal")
    if labels:
        ax.legend(frameon=False, fontsize=8)
    despine(ax)
    return ax


def plot_segment_alignment(x, y, models_x, models_y, path, channel: int = 0, ax=None):
    """Segment-level alignment of correlation-based DTW: both series with
    their segments as coloured bands and the aligned segments connected at
    their centres. Returns the Axes."""
    X, Y = as_series(x), as_series(y)
    ax = ax_or_new(ax, (7.0, 3.4))
    zx = (X[:, channel] - X[:, channel].mean()) / (X[:, channel].std() or 1)
    zy = (Y[:, channel] - Y[:, channel].mean()) / (Y[:, channel].std() or 1)
    off = 4.5
    for k, m in enumerate(models_x):
        ax.axvspan(m.start, m.stop, ymin=0.55, ymax=1.0, color=color(k), alpha=0.18, lw=0)
    for k, m in enumerate(models_y):
        ax.axvspan(m.start, m.stop, ymin=0.0, ymax=0.45, color=color(k), alpha=0.18, lw=0)
    ax.plot(zx, color=INK, lw=1)
    ax.plot(zy - off, color=INK, lw=1)
    for i, j in np.asarray(path):
        a, b = models_x[i], models_y[j]
        ax.plot([(a.start + a.stop) / 2, (b.start + b.stop) / 2], [-0.3, -off + 0.3], color=BRAND, lw=1, alpha=0.7)
    ax.set_yticks([0, -off])
    ax.set_yticklabels(["x", "y"])
    ax.set_xlabel("time")
    despine(ax, keep=("bottom",))
    return ax


def plot_average(collection, average, channel: int = 0, ax=None, label: str = "average"):
    """Members of a cluster (grey) and their (DBA or soft-DTW) average.
    Returns the Axes."""
    ax = ax_or_new(ax, (5.0, 3.0))
    for x in collection:
        ax.plot(as_series(x)[:, channel], color=GRAY, lw=0.6, alpha=0.5)
    ax.plot(as_series(average)[:, channel], color="#D55E00", lw=2.2, label=label)
    ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("time")
    despine(ax)
    return ax

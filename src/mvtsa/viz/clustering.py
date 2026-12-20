"""Figures of clusterings and distance matrices, and the (fuzzy) Sammon
mapping."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from .._base import as_collection, check_random_state
from ._style import BRAND_SEQ, GRAY, INK, ax_or_new, color, despine

__all__ = ["sammon", "fuzzy_sammon", "plot_dendrogram", "plot_cluster_prototypes", "plot_distance_matrix",
           "plot_embedding"]



def _precomputed_mds(n_components, n_init=1):
    """Metric MDS on a precomputed dissimilarity matrix, for old and new scikit-learn.

    scikit-learn 1.8 replaced ``dissimilarity="precomputed"`` by ``metric="precomputed"``.
    """
    from sklearn.manifold import MDS

    try:
        return MDS(n_components, metric="precomputed", random_state=0, n_init=n_init, init="random")
    except TypeError:  # scikit-learn < 1.8
        try:
            return MDS(n_components, dissimilarity="precomputed", random_state=0, n_init=n_init, normalized_stress="auto")
        except TypeError:  # pragma: no cover - very old scikit-learn
            return MDS(n_components, dissimilarity="precomputed", random_state=0, n_init=n_init)

def sammon(D, n_components: int = 2, max_iter: int = 300, tol: float = 1e-7, init=None, random_state=0):
    """Sammon mapping (Sammon, 1969) of a distance matrix by Newton-type
    iterations; returns ``(Y, stress)``. The stress weights the errors of
    small distances more, so local neighbourhoods are preserved."""
    D = np.asarray(D, float)
    n = len(D)
    scale = D[np.triu_indices(n, 1)].sum()
    Dp = D + np.eye(n)
    rng = check_random_state(random_state)
    if init is None:
        from sklearn.manifold import MDS

        Y = _precomputed_mds(n_components, n_init=1).fit_transform(D)
    else:
        Y = np.asarray(init, float)
    Y = Y + 1e-6 * rng.normal(size=Y.shape)
    inv = 1.0 / Dp

    def stress(Y):
        d = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1)) + np.eye(n)
        return float(((Dp - d) ** 2 * inv)[np.triu_indices(n, 1)].sum() / scale), d

    E, d = stress(Y)
    for _ in range(max_iter):
        dinv = 1.0 / d
        delta = inv - dinv
        np.fill_diagonal(delta, 0)
        g = (delta.sum(1)[:, None] * Y - delta @ Y)
        d3 = dinv**3
        np.fill_diagonal(d3, 0)
        h = delta.sum(1)[:, None] - (d3 @ (Y**2) - 2 * Y * (d3 @ Y) + Y**2 * d3.sum(1)[:, None])
        step = g / np.maximum(np.abs(h), 1e-12)
        best = None
        for lr in (1.0, 0.5, 0.25, 0.1, 0.05):
            Yn = Y - lr * step
            En, dn = stress(Yn)
            if En < E:
                best = (Yn, En, dn)
                break
        if best is None:
            break
        Y, En, d = best
        if abs(E - En) < tol * max(E, 1e-12):
            E = En
            break
        E = En
    return Y, E


def fuzzy_sammon(D, U, medoids, m: float = 2.0, max_iter: int = 200, random_state=0):
    """Fuzzy Sammon mapping (Feil, Balaskó and Abonyi, 2007) for relational
    fuzzy clusterings: the data are mapped so that their distances to the
    cluster prototypes (medoids) are preserved with weights :math:`u_{ik}^m`;
    returns ``(Y, Z)``: positions of the objects and of the prototypes."""
    D = np.asarray(D, float)
    U = np.asarray(U, float)
    med = np.asarray(medoids, int)
    Y, _ = sammon(D, random_state=random_state, max_iter=50)
    W = U**m
    Dk = D[:, med]  # distances to the prototypes
    lr = 0.05
    for _ in range(max_iter):
        Z = (W.T @ Y) / W.sum(0)[:, None]
        diff = Y[:, None, :] - Z[None, :, :]
        dist = np.sqrt((diff**2).sum(-1)) + 1e-12
        err = (dist - Dk) / dist
        grad = 2 * (W * err)[:, :, None] * diff
        Y = Y - lr * grad.sum(1) / max(np.abs(Dk).max(), 1e-12)
    Z = (W.T @ Y) / W.sum(0)[:, None]
    return Y, Z


def plot_dendrogram(linkage_matrix, labels=None, ax=None, color_threshold=None, truncate: int | None = None):
    """Dendrogram of a hierarchical clustering. Returns the Axes."""
    from scipy.cluster.hierarchy import dendrogram, set_link_color_palette

    ax = ax_or_new(ax, (7.0, 3.2))
    set_link_color_palette([color(k) for k in range(8)])
    kw = {"truncate_mode": "lastp", "p": truncate} if truncate else {}
    dendrogram(linkage_matrix, labels=None if labels is None else [str(v) for v in labels], ax=ax,
               color_threshold=color_threshold, above_threshold_color=GRAY, leaf_font_size=7, **kw)
    ax.set_ylabel("distance")
    despine(ax)
    return ax


def plot_cluster_prototypes(collection, labels, centers=None, channel: int = 0, ncols: int | None = None):
    """One panel per cluster: members (thin, grey), their mean +- standard
    deviation band (resampled to a common length) and the centre if given
    (``centers`` is a dict label -> centre, or a sequence in the order of the
    sorted labels). Returns the Figure."""
    from ..preprocessing import resample

    C = as_collection(collection)
    lab = np.asarray(labels)
    ks = [k for k in np.unique(lab) if k >= 0]
    nc = ncols or min(len(ks), 4)
    nr = int(np.ceil(len(ks) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.3 * nc + 0.4, 1.9 * nr + 0.3), squeeze=False, sharey=True)
    L = int(np.median([len(x) for x in C]))
    for idx, k in enumerate(ks):
        a = axes[idx // nc, idx % nc]
        mem = [resample(C[i], L)[:, channel] for i in np.flatnonzero(lab == k)]
        for v in mem:
            a.plot(v, color=GRAY, lw=0.5, alpha=0.45)
        M = np.array(mem)
        mu, sd = M.mean(0), M.std(0)
        a.fill_between(np.arange(L), mu - sd, mu + sd, color=color(idx), alpha=0.25, lw=0)
        a.plot(mu, color=color(idx), lw=1.8)
        if centers is not None:
            ck = centers[k] if isinstance(centers, dict) else centers[idx]
            a.plot(resample(ck, L)[:, channel], color=INK, lw=1.2, ls="--")
        a.set_title(f"cluster {k} (n={len(mem)})", fontsize=8)
        a.tick_params(labelsize=7)
        despine(a)
    for idx in range(len(ks), nr * nc):
        axes[idx // nc, idx % nc].set_axis_off()
    fig.tight_layout()
    return fig


def plot_distance_matrix(D, labels=None, ax=None, order: str = "cluster"):
    """Distance matrix heatmap, ordered by labels (``"label"``), by the
    leaves of an average-linkage dendrogram (``"cluster"``) or as given.
    Returns the Axes."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    D = np.asarray(D, float)
    if order == "label" and labels is not None:
        idx = np.argsort(np.asarray(labels), kind="stable")
    elif order == "cluster":
        idx = leaves_list(linkage(squareform((D + D.T) / 2, checks=False), "average"))
    else:
        idx = np.arange(len(D))
    ax = ax_or_new(ax, (4.4, 4.0))
    im = ax.imshow(D[np.ix_(idx, idx)], cmap=BRAND_SEQ, interpolation="nearest")
    if labels is not None:
        lab = np.asarray(labels)[idx]
        for p in np.flatnonzero(lab[1:] != lab[:-1]) + 0.5:
            ax.axhline(p, color="white", lw=0.8)
            ax.axvline(p, color="white", lw=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, pad=0.01, label="distance")
    return ax


def plot_embedding(D, labels=None, method: str = "sammon", ax=None, annotate=None):
    """2-D map of a distance matrix by Sammon mapping, metric MDS or t-SNE,
    coloured by labels. Returns the Axes."""
    D = np.asarray(D, float)
    if method == "sammon":
        Y, stress = sammon(D)
        title = f"Sammon mapping (stress {stress:.3f})"
    elif method == "mds":
        from sklearn.manifold import MDS

        Y = _precomputed_mds(2, n_init=4).fit_transform(D)
        title = "metric MDS"
    elif method == "tsne":
        from sklearn.manifold import TSNE

        Y = TSNE(2, metric="precomputed", init="random", random_state=0, perplexity=min(30, len(D) - 1)).fit_transform(D)
        title = "t-SNE"
    else:
        raise ValueError("method must be 'sammon', 'mds' or 'tsne'")
    ax = ax_or_new(ax, (4.4, 4.0))
    lab = np.zeros(len(D), int) if labels is None else np.asarray(labels)
    uniq = list(np.unique(lab))
    for k in uniq:
        m = lab == k
        ax.scatter(Y[m, 0], Y[m, 1], s=22, color=color(uniq.index(k)), edgecolor="white", lw=0.4, label=str(k))
    if annotate is not None:
        for i, t in enumerate(annotate):
            ax.annotate(str(t), Y[i], fontsize=6, color=INK)
    if labels is not None and len(uniq) <= 12:
        ax.legend(frameon=False, fontsize=7, markerscale=0.8, loc="best")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax

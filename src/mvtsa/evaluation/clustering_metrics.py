"""Clustering quality and retrieval accuracy.

External indices compare a clustering with known classes; internal indices
work on the distance matrix alone (so they apply to any elastic measure);
fuzzy validity indices evaluate membership matrices. Retrieval accuracy is
measured with leave-one-out k-nearest-neighbour classification and with the
precision--recall curve of Bankó (2015, Algorithm 3.1), after Yang and
Shahabi (2004): for every query the number of neighbours needed to retrieve
``r`` items of its class gives the precision at recall ``r``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["purity", "matched_accuracy", "clustering_scores", "silhouette", "dunn_index", "partition_coefficient",
           "partition_entropy", "knn_accuracy", "precision_recall_curve_knn", "mean_average_precision"]


def purity(true, pred) -> float:
    """Fraction of objects in the majority class of their cluster."""
    t, p = np.asarray(true), np.asarray(pred)
    tot = 0
    for c in np.unique(p):
        _, cnt = np.unique(t[p == c], return_counts=True)
        tot += cnt.max()
    return float(tot / len(t))


def matched_accuracy(true, pred) -> float:
    """Accuracy after the optimal one-to-one matching of clusters and classes
    (Hungarian algorithm)."""
    from scipy.optimize import linear_sum_assignment

    t, p = np.asarray(true), np.asarray(pred)
    ct, cp = np.unique(t), np.unique(p)
    M = np.array([[np.sum((t == a) & (p == b)) for b in cp] for a in ct])
    r, c = linear_sum_assignment(-M)
    return float(M[r, c].sum() / len(t))


def clustering_scores(true, pred) -> dict[str, float]:
    """ARI, AMI, NMI, purity and matched accuracy."""
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score

    return {"ari": float(adjusted_rand_score(true, pred)), "ami": float(adjusted_mutual_info_score(true, pred)),
            "nmi": float(normalized_mutual_info_score(true, pred)), "purity": purity(true, pred),
            "accuracy": matched_accuracy(true, pred)}


def silhouette(D, labels) -> float:
    """Mean silhouette width from a distance matrix (noise label -1 ignored)."""
    from sklearn.metrics import silhouette_score

    lab = np.asarray(labels)
    m = lab >= 0
    if len(np.unique(lab[m])) < 2:
        return 0.0
    return float(silhouette_score(np.asarray(D)[np.ix_(m, m)], lab[m], metric="precomputed"))


def dunn_index(D, labels) -> float:
    """Smallest between-cluster distance divided by the largest cluster diameter."""
    D = np.asarray(D)
    lab = np.asarray(labels)
    ks = [k for k in np.unique(lab) if k >= 0]
    if len(ks) < 2:
        return 0.0
    diam = max(D[np.ix_(lab == k, lab == k)].max() for k in ks)
    sep = min(D[np.ix_(lab == a, lab == b)].min() for i, a in enumerate(ks) for b in ks[i + 1:])
    return float(sep / diam) if diam > 0 else float("inf")


def partition_coefficient(U) -> float:
    """Bezdek's partition coefficient of a membership matrix (N, c)."""
    U = np.asarray(U)
    return float(np.mean(np.sum(U**2, axis=1)))


def partition_entropy(U) -> float:
    """Bezdek's partition entropy of a membership matrix (N, c)."""
    U = np.clip(np.asarray(U), 1e-12, 1.0)
    return float(-np.mean(np.sum(U * np.log(U), axis=1)))


def knn_accuracy(D, labels, k: int = 1) -> float:
    """Leave-one-out k-NN classification accuracy from a distance matrix
    (``1 -`` the 1-NN error rate of the UCR experiments)."""
    D = np.asarray(D, float).copy()
    np.fill_diagonal(D, np.inf)
    y = np.asarray(labels)
    idx = np.argsort(D, axis=1)[:, :k]
    pred = []
    for row in idx:
        vals, cnt = np.unique(y[row], return_counts=True)
        pred.append(vals[np.argmax(cnt)])
    return float(np.mean(np.array(pred) == y))


def precision_recall_curve_knn(D, labels, r_items: int = 10) -> np.ndarray:
    """Precision at recall levels ``r = 1..r_items`` (Bankó, 2015, Alg. 3.1).

    For every query the neighbours are retrieved in order of distance; when
    the ``r``-th item of the query's class is reached after ``k`` retrieved
    items, the precision at recall ``r`` is ``r/k``. The curve is averaged
    over all queries; classes with fewer than ``r_items + 1`` members limit
    ``r_items``.
    """
    D = np.asarray(D, float)
    y = np.asarray(labels)
    _, cnt = np.unique(y, return_counts=True)
    R = int(min(r_items, cnt.min() - 1))
    if R < 1:
        raise ValueError("every class needs at least two members")
    prec = np.zeros(R)
    for i in range(len(y)):
        d = D[i].copy()
        d[i] = np.inf
        order = np.argsort(d, kind="stable")[: len(y) - 1]
        rel = np.cumsum(y[order] == y[i])
        for r in range(1, R + 1):
            k = int(np.searchsorted(rel, r) + 1)
            prec[r - 1] += r / k
    return prec / len(y)


def mean_average_precision(D, labels) -> float:
    """Mean average precision of leave-one-out retrieval."""
    D = np.asarray(D, float)
    y = np.asarray(labels)
    aps = []
    for i in range(len(y)):
        d = D[i].copy()
        d[i] = np.inf
        order = np.argsort(d, kind="stable")[: len(y) - 1]
        rel = (y[order] == y[i]).astype(float)
        if rel.sum() == 0:
            continue
        hits = np.cumsum(rel)
        aps.append(float(np.sum(hits * rel / np.arange(1, len(rel) + 1)) / rel.sum()))
    return float(np.mean(aps)) if aps else 0.0

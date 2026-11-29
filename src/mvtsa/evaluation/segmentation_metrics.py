"""Accuracy of segmentations and state sequences.

Change point detection is evaluated with tolerance-based precision, recall
and F1 (each true change point can be matched once, within ``margin``
samples), the covering metric of image segmentation adopted for time series
by van den Burg and Williams (2020), the Hausdorff distance of the change
point sets and the annotation error (difference of the numbers of change
points). State detection is evaluated with the adjusted Rand index and
adjusted mutual information of the per-sample labels, which are invariant to
the naming of the states.
"""

from __future__ import annotations

import numpy as np

from .._base import Segmentation

__all__ = ["change_point_scores", "f1_score_cp", "covering", "hausdorff", "annotation_error",
           "mean_boundary_error", "state_scores", "evaluate_segmentation"]


def _cps(s, n_samples=None):
    if isinstance(s, Segmentation):
        return s.change_points, s.n_samples
    a = np.asarray(sorted(set(int(v) for v in np.ravel(s))), dtype=int)
    return a, n_samples


def change_point_scores(true, pred, margin: int = 5, n_samples: int | None = None) -> dict[str, float]:
    """Precision, recall and F1 of change points with a tolerance ``margin``.

    A predicted change point is a true positive if it lies within ``margin``
    samples of a true one that has not been matched yet (greedy matching in
    order of distance). With no true and no predicted change points all
    scores are 1.
    """
    t, _ = _cps(true, n_samples)
    p, _ = _cps(pred, n_samples)
    if len(t) == 0 and len(p) == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0}
    pairs = sorted(((abs(int(a) - int(b)), i, j) for i, a in enumerate(t) for j, b in enumerate(p)
                    if abs(int(a) - int(b)) <= margin))
    mt, mp = set(), set()
    for _, i, j in pairs:
        if i not in mt and j not in mp:
            mt.add(i)
            mp.add(j)
    tp = len(mt)
    prec = tp / len(p) if len(p) else (1.0 if len(t) == 0 else 0.0)
    rec = tp / len(t) if len(t) else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "tp": int(tp)}


def f1_score_cp(true, pred, margin: int = 5) -> float:
    """F1 of change points (see :func:`change_point_scores`)."""
    return change_point_scores(true, pred, margin)["f1"]


def covering(true, pred, n_samples: int | None = None) -> float:
    """Covering of the true segmentation by the predicted one:
    :math:`C(G,G')=\\frac1T\\sum_{A\\in G}\\lvert A\\rvert\\max_{A'\\in G'}J(A,A')`
    with the Jaccard index :math:`J` of the segments (1 = identical)."""
    t, n1 = _cps(true, n_samples)
    p, n2 = _cps(pred, n_samples)
    T = n1 or n2 or n_samples
    if T is None:
        raise ValueError("n_samples is required for change point arrays")
    gb = np.r_[0, t, T]
    pb = np.r_[0, p, T]
    tot = 0.0
    for a, b in zip(gb[:-1], gb[1:], strict=True):
        best = 0.0
        for c, d in zip(pb[:-1], pb[1:], strict=True):
            inter = max(0, min(b, d) - max(a, c))
            if inter:
                best = max(best, inter / (max(b, d) - min(a, c)))
        tot += (b - a) * best
    return float(tot / T)


def hausdorff(true, pred) -> float:
    """Hausdorff distance of the two change point sets (inf if exactly one is empty)."""
    t, _ = _cps(true)
    p, _ = _cps(pred)
    if len(t) == 0 and len(p) == 0:
        return 0.0
    if len(t) == 0 or len(p) == 0:
        return float("inf")
    D = np.abs(t[:, None] - p[None, :])
    return float(max(D.min(1).max(), D.min(0).max()))


def annotation_error(true, pred) -> int:
    """Absolute difference of the numbers of change points."""
    return abs(len(_cps(true)[0]) - len(_cps(pred)[0]))


def mean_boundary_error(true, pred) -> float:
    """Mean distance of every true change point to the nearest predicted one."""
    t, _ = _cps(true)
    p, _ = _cps(pred)
    if len(t) == 0:
        return 0.0
    if len(p) == 0:
        return float("inf")
    return float(np.abs(t[:, None] - p[None, :]).min(1).mean())


def state_scores(true_labels, pred_labels) -> dict[str, float]:
    """Adjusted Rand index, adjusted mutual information and normalized mutual
    information of per-sample state (or segment) labels."""
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score

    a, b = np.asarray(true_labels), np.asarray(pred_labels)
    return {"ari": float(adjusted_rand_score(a, b)), "ami": float(adjusted_mutual_info_score(a, b)),
            "nmi": float(normalized_mutual_info_score(a, b))}


def evaluate_segmentation(true, pred, n_samples: int | None = None, margin: int | float = 0.01,
                          true_states=None) -> dict[str, float]:
    """All segmentation scores at once.

    ``margin`` may be a fraction of the series length. If ``true_states`` (per
    segment of ``true``) are given and ``pred`` carries state labels, the
    state detection scores are added; the segment-label ARI is always added.
    """
    t, n1 = _cps(true, n_samples)
    p, n2 = _cps(pred, n_samples)
    T = n1 or n2 or n_samples
    m = int(round(margin * T)) if isinstance(margin, float) and margin < 1 else int(margin)
    out = change_point_scores(t, p, m)
    out.update({"covering": covering(t, p, T), "hausdorff": hausdorff(t, p), "annotation_error": annotation_error(t, p),
                "n_true": int(len(t)), "n_pred": int(len(p)), "margin": m})
    st = Segmentation(t, T)
    sp = pred if isinstance(pred, Segmentation) else Segmentation(p, T)
    out["segment_ari"] = state_scores(st.to_labels(), sp.to_labels())["ari"]
    if true_states is not None and sp.labels is not None:
        st2 = st.with_labels(true_states)
        s = state_scores(st2.to_labels(states=True), sp.to_labels(states=True))
        out.update({f"state_{k}": v for k, v in s.items()})
    return out

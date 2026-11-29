"""Interpretable feature vectors of series and segments.

Feature-based representations turn a (multivariate) series into a fixed
vector, which makes any vector method (clustering, classification, drift
tests) applicable and is competitive in accuracy and speed (Lubba et al.,
2019, catch22; Fulcher and Jones, 2017, hctsa). :func:`extract_features`
computes a compact, documented set inspired by catch22 for every channel,
plus the cross-correlations of the channels; :func:`signature_features`
computes the truncated path signature (Lyons; Chevyrev and Kormilitzin,
2016), a representation of the order of events across channels that is
invariant to reparameterization (time warping).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .._base import as_collection, as_series

__all__ = ["FEATURES", "extract_features", "feature_matrix", "permutation_entropy", "signature_features"]


def _acf(x, maxlag):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: maxlag + 1]
    return ac / ac[0] if ac[0] > 0 else np.zeros(maxlag + 1)


def permutation_entropy(x, order: int = 3, delay: int = 1, normalize: bool = True) -> float:
    """Permutation entropy of the ordinal patterns of length ``order``
    (Bandt and Pompe, 2002)."""
    v = np.asarray(x, float).ravel()
    n = len(v) - (order - 1) * delay
    if n <= 1:
        return 0.0
    emb = np.column_stack([v[i * delay:i * delay + n] for i in range(order)])
    pat = np.argsort(emb, axis=1)
    codes = (pat * (order ** np.arange(order))).sum(1)
    _, cnt = np.unique(codes, return_counts=True)
    p = cnt / cnt.sum()
    h = float(-(p * np.log(p)).sum())
    if normalize:
        import math

        h /= np.log(math.factorial(order))
    return h


def _channel_features(x):
    n = len(x)
    sd = x.std()
    z = (x - x.mean()) / sd if sd > 0 else np.zeros(n)
    ac = _acf(x, min(n - 1, 50)) if n > 2 else np.zeros(2)
    first_zero = next((k for k in range(1, len(ac)) if ac[k] <= 0), len(ac))
    first_e = next((k for k in range(1, len(ac)) if ac[k] <= 1 / np.e), len(ac))
    t = np.arange(n)
    slope = float(np.polyfit(t, x, 1)[0]) if n > 1 else 0.0
    d = np.diff(x)
    act = np.var(x)
    mob = np.sqrt(np.var(d) / act) if act > 0 and n > 2 else 0.0
    dd = np.diff(d)
    comp = (np.sqrt(np.var(dd) / np.var(d)) / mob) if n > 3 and np.var(d) > 0 and mob > 0 else 0.0
    above = z > 0
    runs = np.diff(np.flatnonzero(np.diff(np.r_[False, above, False].astype(int)) != 0))
    longest_above = int(runs[::2].max()) if len(runs) else 0
    ps = np.abs(np.fft.rfft(z)) ** 2
    ps = ps[1:] / ps[1:].sum() if ps[1:].sum() > 0 else np.ones(max(len(ps) - 1, 1)) / max(len(ps) - 1, 1)
    spec_ent = float(-(ps[ps > 0] * np.log(ps[ps > 0])).sum() / np.log(max(len(ps), 2)))
    centroid = float((np.arange(1, len(ps) + 1) * ps).sum() / max(len(ps), 1))
    return {
        "mean": float(x.mean()),
        "std": float(sd),
        "skewness": float(stats.skew(x)) if sd > 0 else 0.0,
        "kurtosis": float(stats.kurtosis(x)) if sd > 0 else 0.0,
        "slope": slope,
        "acf1": float(ac[1]) if len(ac) > 1 else 0.0,
        "acf_first_zero": float(first_zero),
        "acf_first_1e": float(first_e),
        "hjorth_mobility": float(mob),
        "hjorth_complexity": float(comp),
        "zero_crossing_rate": float(np.mean(np.diff(np.sign(z)) != 0)) if n > 1 else 0.0,
        "longest_above_mean": float(longest_above / n),
        "permutation_entropy": permutation_entropy(x),
        "spectral_entropy": spec_ent,
        "spectral_centroid": centroid,
        "iqr": float(np.subtract(*np.percentile(x, [75, 25]))),
        "mean_abs_change": float(np.mean(np.abs(d))) if n > 1 else 0.0,
    }


#: names of the per-channel features of :func:`extract_features`
FEATURES = tuple(_channel_features(np.random.default_rng(0).normal(size=64)).keys())


def extract_features(X, names=None, cross: bool = True) -> dict[str, float]:
    """Feature dictionary of one (multivariate) series: every feature of
    :data:`FEATURES` for every channel (``"x0:mean"``...) and, if ``cross``,
    the correlations of the channel pairs (``"corr:0-1"``...)."""
    A = as_series(X)
    nm = [f"x{j}" for j in range(A.shape[1])] if names is None else list(names)
    out = {}
    for j in range(A.shape[1]):
        for k, v in _channel_features(A[:, j]).items():
            out[f"{nm[j]}:{k}"] = v
    if cross and A.shape[1] > 1:
        C = np.corrcoef(A.T)
        C = np.nan_to_num(C)
        for i in range(A.shape[1]):
            for j in range(i + 1, A.shape[1]):
                out[f"corr:{nm[i]}-{nm[j]}"] = float(C[i, j])
    return out


def feature_matrix(collection, standardize: bool = True, **kwargs):
    """Feature matrix of a collection as a pandas DataFrame (one row per series)."""
    import pandas as pd

    df = pd.DataFrame([extract_features(x, **kwargs) for x in as_collection(collection)])
    if standardize:
        sd = df.std().replace(0, 1.0)
        df = (df - df.mean()) / sd
    return df.fillna(0.0)


def signature_features(X, depth: int = 2, add_time: bool = True, lead_lag: bool = False) -> np.ndarray:
    """Truncated path signature (levels 1..``depth``, ``depth <= 3``) of a
    multivariate series viewed as a piecewise linear path.

    Level 1 holds the total increments, level 2 the signed areas and
    co-movements of the channel pairs, level 3 their third-order iterated
    integrals. The signature is computed exactly with Chen's identity:
    for a linear piece with increment :math:`\\Delta` the signature is
    :math:`(\\Delta,\\Delta^{\\otimes2}/2,\\Delta^{\\otimes3}/6)`.

    Parameters
    ----------
    add_time : bool
        Append normalized time as a channel (makes the signature sensitive
        to the speed of the path).
    lead_lag : bool
        Lead--lag transform (captures quadratic variation).
    """
    A = as_series(X)
    if lead_lag:
        rep = np.repeat(A, 2, axis=0)
        A = np.hstack([rep[1:], rep[:-1]])
    if add_time:
        A = np.hstack([A, np.linspace(0, 1, len(A))[:, None]])
    d = A.shape[1]
    S1 = np.zeros(d)
    S2 = np.zeros((d, d))
    S3 = np.zeros((d, d, d))
    for D in np.diff(A, axis=0):
        L2 = np.outer(D, D) / 2.0
        L3 = np.einsum("i,j,k->ijk", D, D, D) / 6.0 if depth >= 3 else None
        if depth >= 3:
            S3 = S3 + np.einsum("ij,k->ijk", S2, D) + np.einsum("i,jk->ijk", S1, L2) + L3
        S2 = S2 + np.outer(S1, D) + L2
        S1 = S1 + D
    parts = [S1]
    if depth >= 2:
        parts.append(S2.ravel())
    if depth >= 3:
        parts.append(S3.ravel())
    return np.concatenate(parts)

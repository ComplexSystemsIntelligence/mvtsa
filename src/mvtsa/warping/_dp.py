"""Dynamic-programming kernels of the elastic distances.

Loop-based code compiled by numba when available (see :mod:`mvtsa._numba`).
All functions work on precomputed local cost matrices or on 2-D float
arrays, never on Python objects, so that they compile in nopython mode.
"""

from __future__ import annotations

import numpy as np

from .._numba import njit

INF = np.inf

# step patterns
SYMMETRIC1 = 0  # steps (1,0), (0,1), (1,1); every cell cost counted once
SYMMETRIC2 = 1  # as SYMMETRIC1 but the diagonal step counts the cell cost twice
ASYMMETRIC = 2  # steps (1,0), (1,1), (1,2): the query index advances at every step


@njit
def accumulate(C, mask, step, penalty, open_begin, open_end):  # pragma: no cover - compiled
    """Accumulated cost matrix ``D`` of shape ``(n+1, m+1)``.

    ``mask[i, j]`` is False outside the admissible window; ``penalty`` is
    added to every non-diagonal step (amerced / penalized DTW).
    ``open_begin`` lets the path start anywhere in the second series
    (subsequence matching).
    """
    n, m = C.shape
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0
    if open_begin:
        for j in range(m + 1):
            D[0, j] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if not mask[i - 1, j - 1]:
                continue
            c = C[i - 1, j - 1]
            if step == 0:
                a = D[i - 1, j - 1] + c
                b = D[i - 1, j] + c + penalty
                d = D[i, j - 1] + c + penalty
            elif step == 1:
                a = D[i - 1, j - 1] + 2.0 * c
                b = D[i - 1, j] + c + penalty
                d = D[i, j - 1] + c + penalty
            else:
                a = D[i - 1, j - 1] + c
                b = D[i - 1, j] + c + penalty
                d = D[i - 1, j - 2] + c + penalty if j >= 2 else INF
            best = a
            if b < best:
                best = b
            if d < best:
                best = d
            D[i, j] = best
    return D


@njit
def backtrack(D, C, step, penalty, open_begin):  # pragma: no cover - compiled
    """Optimal warping path (list of index pairs) by backtracking ``D``."""
    n = D.shape[0] - 1
    m = D.shape[1] - 1
    i, j = n, m
    pi = np.empty(n + m, dtype=np.int64)
    pj = np.empty(n + m, dtype=np.int64)
    k = 0
    while i > 0 and j > 0:
        pi[k] = i - 1
        pj[k] = j - 1
        k += 1
        if open_begin and i == 1:
            break
        c = C[i - 1, j - 1]
        if step == 0:
            a = D[i - 1, j - 1] + c
            b = D[i - 1, j] + c + penalty
            d = D[i, j - 1] + c + penalty
            if a <= b and a <= d:
                i -= 1
                j -= 1
            elif b <= d:
                i -= 1
            else:
                j -= 1
        elif step == 1:
            a = D[i - 1, j - 1] + 2.0 * c
            b = D[i - 1, j] + c + penalty
            d = D[i, j - 1] + c + penalty
            if a <= b and a <= d:
                i -= 1
                j -= 1
            elif b <= d:
                i -= 1
            else:
                j -= 1
        else:
            a = D[i - 1, j - 1] + c
            b = D[i - 1, j] + c + penalty
            d = D[i - 1, j - 2] + c + penalty if j >= 2 else INF
            if a <= b and a <= d:
                i -= 1
                j -= 1
            elif b <= d:
                i -= 1
            else:
                i -= 1
                j -= 2
    out = np.empty((k, 2), dtype=np.int64)
    for t in range(k):
        out[t, 0] = pi[k - 1 - t]
        out[t, 1] = pj[k - 1 - t]
    return out


@njit
def soft_dtw_forward(C, gamma):  # pragma: no cover - compiled
    """Soft-DTW accumulated matrix ``R`` (Cuturi and Blondel, 2017)."""
    n, m = C.shape
    R = np.full((n + 2, m + 2), INF)
    R[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            r0 = -R[i - 1, j - 1] / gamma
            r1 = -R[i - 1, j] / gamma
            r2 = -R[i, j - 1] / gamma
            rmax = max(r0, max(r1, r2))
            s = np.exp(r0 - rmax) + np.exp(r1 - rmax) + np.exp(r2 - rmax)
            R[i, j] = C[i - 1, j - 1] - gamma * (np.log(s) + rmax)
    return R


@njit
def soft_dtw_backward(C, R, gamma):  # pragma: no cover - compiled
    """Gradient of soft-DTW w.r.t. the cost matrix: the expected alignment
    matrix ``E`` (Cuturi and Blondel, 2017, Algorithm 2)."""
    n, m = C.shape
    D = np.zeros((n + 2, m + 2))
    D[1:n + 1, 1:m + 1] = C
    E = np.zeros((n + 2, m + 2))
    E[n + 1, m + 1] = 1.0
    Rc = R.copy()
    for i in range(1, n + 1):
        Rc[i, m + 1] = -INF
    for j in range(1, m + 1):
        Rc[n + 1, j] = -INF
    Rc[n + 1, m + 1] = R[n, m]
    for j in range(m, 0, -1):
        for i in range(n, 0, -1):
            a = np.exp((Rc[i + 1, j] - Rc[i, j] - D[i + 1, j]) / gamma)
            b = np.exp((Rc[i, j + 1] - Rc[i, j] - D[i, j + 1]) / gamma)
            c = np.exp((Rc[i + 1, j + 1] - Rc[i, j] - D[i + 1, j + 1]) / gamma)
            E[i, j] = E[i + 1, j] * a + E[i, j + 1] * b + E[i + 1, j + 1] * c
    return E[1:n + 1, 1:m + 1]


@njit
def lcss_kernel(x, y, eps, delta):  # pragma: no cover - compiled
    n, m = x.shape[0], y.shape[0]
    L = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if delta >= 0 and abs(i - j) > delta:
                L[i, j] = max(L[i - 1, j], L[i, j - 1])
                continue
            match = True
            for k in range(x.shape[1]):
                if abs(x[i - 1, k] - y[j - 1, k]) > eps:
                    match = False
                    break
            if match:
                L[i, j] = L[i - 1, j - 1] + 1.0
            else:
                L[i, j] = max(L[i - 1, j], L[i, j - 1])
    return L[n, m]


@njit
def edr_kernel(x, y, eps):  # pragma: no cover - compiled
    n, m = x.shape[0], y.shape[0]
    D = np.zeros((n + 1, m + 1))
    for i in range(n + 1):
        D[i, 0] = i
    for j in range(m + 1):
        D[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0.0
            for k in range(x.shape[1]):
                if abs(x[i - 1, k] - y[j - 1, k]) > eps:
                    sub = 1.0
                    break
            D[i, j] = min(D[i - 1, j - 1] + sub, min(D[i - 1, j] + 1.0, D[i, j - 1] + 1.0))
    return D[n, m]


@njit
def erp_kernel(x, y, g):  # pragma: no cover - compiled
    n, m = x.shape[0], y.shape[0]
    D = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        s = 0.0
        for k in range(x.shape[1]):
            s += abs(x[i - 1, k] - g[k])
        D[i, 0] = D[i - 1, 0] + s
    for j in range(1, m + 1):
        s = 0.0
        for k in range(y.shape[1]):
            s += abs(y[j - 1, k] - g[k])
        D[0, j] = D[0, j - 1] + s
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dxy = 0.0
            dxg = 0.0
            dyg = 0.0
            for k in range(x.shape[1]):
                dxy += abs(x[i - 1, k] - y[j - 1, k])
                dxg += abs(x[i - 1, k] - g[k])
                dyg += abs(y[j - 1, k] - g[k])
            D[i, j] = min(D[i - 1, j - 1] + dxy, min(D[i - 1, j] + dxg, D[i, j - 1] + dyg))
    return D[n, m]


@njit
def _l2(a, b):  # pragma: no cover - compiled
    s = 0.0
    for k in range(a.shape[0]):
        d = a[k] - b[k]
        s += d * d
    return np.sqrt(s)


@njit
def twed_kernel(x, tx, y, ty, nu, lam):  # pragma: no cover - compiled
    """Time warp edit distance (Marteau, 2009)."""
    n, m = x.shape[0], y.shape[0]
    d = x.shape[1]
    X = np.zeros((n + 1, d))
    Y = np.zeros((m + 1, d))
    X[1:] = x
    Y[1:] = y
    TX = np.zeros(n + 1)
    TY = np.zeros(m + 1)
    TX[1:] = tx
    TY[1:] = ty
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c1 = D[i - 1, j] + _l2(X[i], X[i - 1]) + nu * (TX[i] - TX[i - 1]) + lam
            c2 = D[i, j - 1] + _l2(Y[j], Y[j - 1]) + nu * (TY[j] - TY[j - 1]) + lam
            c3 = (D[i - 1, j - 1] + _l2(X[i], Y[j]) + _l2(X[i - 1], Y[j - 1])
                  + nu * (abs(TX[i] - TY[j]) + abs(TX[i - 1] - TY[j - 1])))
            D[i, j] = min(c1, min(c2, c3))
    return D[n, m]


@njit
def _msm_cost(xi, xprev, yj, c):  # pragma: no cover - compiled
    if (xprev <= xi <= yj) or (xprev >= xi >= yj):
        return c
    return c + min(abs(xi - xprev), abs(xi - yj))


@njit
def msm_kernel(x, y, c):  # pragma: no cover - compiled
    """Move--split--merge distance (Stefan, Athitsos and Das, 2013), univariate."""
    n, m = x.shape[0], y.shape[0]
    D = np.zeros((n, m))
    D[0, 0] = abs(x[0] - y[0])
    for i in range(1, n):
        D[i, 0] = D[i - 1, 0] + _msm_cost(x[i], x[i - 1], y[0], c)
    for j in range(1, m):
        D[0, j] = D[0, j - 1] + _msm_cost(y[j], y[j - 1], x[0], c)
    for i in range(1, n):
        for j in range(1, m):
            a = D[i - 1, j - 1] + abs(x[i] - y[j])
            b = D[i - 1, j] + _msm_cost(x[i], x[i - 1], y[j], c)
            d = D[i, j - 1] + _msm_cost(y[j], y[j - 1], x[i], c)
            D[i, j] = min(a, min(b, d))
    return D[n - 1, m - 1]


@njit
def gak_kernel(K):  # pragma: no cover - compiled
    """Log global alignment kernel from a log local-kernel matrix (log domain)."""
    n, m = K.shape
    M = np.full((n + 1, m + 1), -INF)
    M[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a = M[i - 1, j - 1]
            b = M[i - 1, j]
            c = M[i, j - 1]
            mx = max(a, max(b, c))
            if mx == -INF:
                continue
            M[i, j] = K[i - 1, j - 1] + mx + np.log(np.exp(a - mx) + np.exp(b - mx) + np.exp(c - mx))
    return M[n, m]


@njit
def needleman_wunsch(S, gap):  # pragma: no cover - compiled
    """Global alignment score matrix from a substitution score matrix ``S``
    (n x m) and a linear gap penalty."""
    n, m = S.shape
    F = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        F[i, 0] = -gap * i
    for j in range(1, m + 1):
        F[0, j] = -gap * j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            F[i, j] = max(F[i - 1, j - 1] + S[i - 1, j - 1], max(F[i - 1, j] - gap, F[i, j - 1] - gap))
    return F


@njit
def smith_waterman(S, gap):  # pragma: no cover - compiled
    """Local alignment score matrix (Smith and Waterman, 1981)."""
    n, m = S.shape
    H = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            H[i, j] = max(0.0, max(H[i - 1, j - 1] + S[i - 1, j - 1], max(H[i - 1, j] - gap, H[i, j - 1] - gap)))
    return H

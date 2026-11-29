"""Gaussian hidden Markov models for state detection.

A hidden Markov model (Rabiner, 1989) explains the series by a latent
state sequence with Markov transitions and Gaussian emissions; recurring
operating regimes receive the same state label. Parameters are estimated by
the Baum--Welch (EM) algorithm in the log domain, the state sequence by the
Viterbi algorithm. A "sticky" prior on self-transitions (Fox et al., 2011)
discourages fast switching and yields longer, more plausible segments.
"""

from __future__ import annotations

import numpy as np

from .._base import BaseSegmenter, Segmentation, check_random_state

__all__ = ["GaussianHMMSegmenter"]


class GaussianHMMSegmenter(BaseSegmenter):
    """State detection with a Gaussian HMM.

    Parameters
    ----------
    n_states : int or "bic"
        Number of hidden states, or select it from 1..``max_states`` by BIC.
    covariance : {"full", "diag"}
    sticky : float
        Pseudo-count added to the self-transitions in every M-step.
    max_iter, tol : int, float
    n_init : int
        Restarts from different k-means initializations (best likelihood kept).
    max_states : int
        Upper bound for ``n_states="bic"``.
    standardize : bool
    random_state : int, optional
    min_duration : int
        Runs of a state shorter than this are absorbed by their neighbours
        after decoding (see :func:`mvtsa.simplify.smooth_states`).

    Attributes
    ----------
    means_, covars_, transmat_, startprob_ : arrays
    log_likelihood_ : float
    posteriors_ : array (T, K)
        Smoothed state probabilities.
    states_ : array (T,)
        Viterbi state sequence.
    """

    def __init__(self, n_states=3, covariance: str = "full", sticky: float = 0.0, max_iter: int = 100,
                 tol: float = 1e-4, n_init: int = 2, max_states: int = 8, standardize: bool = True, random_state=0,
                 min_duration: int = 1):
        self.n_states = n_states
        self.covariance = covariance
        self.sticky = sticky
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.max_states = max_states
        self.standardize = standardize
        self.random_state = random_state
        self.min_duration = min_duration

    # --------------------------------------------------------------- emissions
    def _log_emission(self, X, means, covars):
        T, n = X.shape
        K = len(means)
        out = np.empty((T, K))
        for k in range(K):
            d = X - means[k]
            if self.covariance == "diag":
                v = covars[k]
                out[:, k] = -0.5 * (n * np.log(2 * np.pi) + np.sum(np.log(v)) + np.sum(d * d / v, axis=1))
            else:
                L = np.linalg.cholesky(covars[k])
                z = np.linalg.solve(L, d.T)
                out[:, k] = -0.5 * (n * np.log(2 * np.pi) + 2 * np.sum(np.log(np.diag(L))) + np.sum(z * z, axis=0))
        return out

    def _forward_backward(self, logB, logA, logpi):
        """Scaled forward--backward recursion (Rabiner, 1989)."""
        T, K = logB.shape
        mx = logB.max(1, keepdims=True)
        B = np.exp(logB - mx)
        A = np.exp(logA)
        alpha = np.empty((T, K))
        c = np.empty(T)
        a = np.exp(logpi) * B[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ A) * B[t]
            c[t] = a.sum()
            alpha[t] = a / c[t]
        beta = np.empty((T, K))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(1, keepdims=True)
        xi = A * (alpha[:-1].T @ ((B[1:] * beta[1:]) / c[1:, None]))
        ll = float(np.sum(np.log(c)) + mx.sum())
        return ll, gamma, xi

    def _viterbi(self, logB, logA, logpi):
        T, K = logB.shape
        D = np.empty((T, K))
        P = np.zeros((T, K), dtype=int)
        D[0] = logpi + logB[0]
        for t in range(1, T):
            M = D[t - 1][:, None] + logA
            P[t] = np.argmax(M, axis=0)
            D[t] = M[P[t], np.arange(K)] + logB[t]
        s = np.empty(T, dtype=int)
        s[-1] = int(np.argmax(D[-1]))
        for t in range(T - 1, 0, -1):
            s[t - 1] = P[t, s[t]]
        return s

    def _fit_once(self, X, K, seed):
        from sklearn.cluster import KMeans

        T, n = X.shape
        km = KMeans(K, n_init=3, random_state=seed).fit(X)
        lab = km.labels_
        reg = 1e-3 * np.var(X, axis=0).mean() + 1e-9
        means = km.cluster_centers_.copy()
        covars = []
        for k in range(K):
            Xk = X[lab == k] if np.sum(lab == k) > n else X
            C = np.cov(Xk.T).reshape(n, n) + reg * np.eye(n)
            covars.append(np.diag(C).copy() if self.covariance == "diag" else C)
        A = np.full((K, K), 0.1 / max(K - 1, 1))
        np.fill_diagonal(A, 0.9)
        if K == 1:
            A = np.ones((1, 1))
        pi = np.full(K, 1.0 / K)
        prev = -np.inf
        ll = prev
        for _ in range(self.max_iter):
            logB = self._log_emission(X, means, covars)
            ll, gamma, xi = self._forward_backward(logB, np.log(A + 1e-300), np.log(pi + 1e-300))
            w = gamma.sum(0) + 1e-12
            means = (gamma.T @ X) / w[:, None]
            covars = []
            for k in range(K):
                d = X - means[k]
                if self.covariance == "diag":
                    covars.append((gamma[:, k] @ (d * d)) / w[k] + reg)
                else:
                    covars.append((gamma[:, k, None] * d).T @ d / w[k] + reg * np.eye(n))
            xi = xi + self.sticky * np.eye(K)
            A = xi / xi.sum(1, keepdims=True)
            pi = gamma[0] + 1e-6
            pi /= pi.sum()
            if abs(ll - prev) < self.tol * max(1.0, abs(ll)):
                break
            prev = ll
        return ll, means, covars, A, pi

    def _n_params(self, K, n):
        cov = n if self.covariance == "diag" else n * (n + 1) // 2
        return K * (n + cov) + K * (K - 1) + (K - 1)

    def _fit_k(self, X, K):
        rng = check_random_state(self.random_state)
        best = None
        for _ in range(max(1, self.n_init)):
            res = self._fit_once(X, K, int(rng.integers(2**31 - 1)))
            if best is None or res[0] > best[0]:
                best = res
        return best

    def _segment(self, X):
        A = X
        self._loc, self._scale = np.zeros(X.shape[1]), np.ones(X.shape[1])
        if self.standardize:
            sd = X.std(0)
            self._loc, self._scale = X.mean(0), np.where(sd < 1e-12, 1.0, sd)
            A = (X - self._loc) / self._scale
        T, n = A.shape
        if self.n_states == "bic":
            scores = {}
            fits = {}
            for K in range(1, int(self.max_states) + 1):
                fits[K] = self._fit_k(A, K)
                scores[K] = -2 * fits[K][0] + self._n_params(K, n) * np.log(T)
            K = min(scores, key=scores.get)
            self.bic_ = scores
            ll, means, covars, Am, pi = fits[K]
        else:
            K = int(self.n_states)
            ll, means, covars, Am, pi = self._fit_k(A, K)
        self.means_, self.covars_, self.transmat_, self.startprob_ = means, covars, Am, pi
        self.log_likelihood_ = ll
        self.n_states_ = K
        logB = self._log_emission(A, means, covars)
        _, self.posteriors_, _ = self._forward_backward(logB, np.log(Am + 1e-300), np.log(pi + 1e-300))
        s = self._viterbi(logB, np.log(Am + 1e-300), np.log(pi + 1e-300))
        if self.min_duration > 1:
            from ..simplify import smooth_states

            s = smooth_states(s, self.min_duration)
        self.states_ = s
        seg = Segmentation.from_labels(s, meta={"method": "GaussianHMMSegmenter", "n_states": K})
        # keep the HMM state numbering (from_labels renumbers by order of appearance)
        starts = np.r_[0, seg.change_points]
        seg.labels = s[starts]
        return seg

    def predict(self, X) -> np.ndarray:
        """Viterbi states of new data with the fitted model."""
        A = np.asarray(X, float)
        if A.ndim == 1:
            A = A[:, None]
        A = (A - self._loc) / self._scale
        logB = self._log_emission(A, self.means_, self.covars_)
        return self._viterbi(logB, np.log(self.transmat_ + 1e-300), np.log(self.startprob_ + 1e-300))

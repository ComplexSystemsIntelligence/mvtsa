"""Bayesian on-line change point detection (Adams and MacKay, 2007).

The run length :math:`r_t` (time since the last change) is tracked by an
exact recursion. Within a run the observations are i.i.d. Gaussian with
unknown mean and covariance under a conjugate Normal--inverse-Wishart prior
(``model="full"``) or independent Normal--Gamma priors per variable
(``model="diag"``); the predictive density is a multivariate Student t.
The hazard is constant, :math:`H=1/\\lambda`.

Because :math:`P(r_t=0\\mid x_{1:t})=H` for a constant hazard, the change
evidence is read with a short delay: ``change_probability_[t]`` is the
posterior probability, after ``delay`` further samples, that a new run
started at ``t``.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from scipy.special import gammaln

from .._base import BaseSegmenter, Segmentation

__all__ = ["BOCPD"]


def _logsumexp(v):
    m = np.max(v)
    if not np.isfinite(m):
        return m
    return m + np.log(np.sum(np.exp(v - m)))


class BOCPD(BaseSegmenter):
    """Bayesian on-line change point detection.

    Parameters
    ----------
    hazard : float
        Expected run length :math:`\\lambda` (samples between changes).
    model : {"full", "diag"}
        Normal--inverse-Wishart (full covariance) or independent
        Normal--Gamma models.
    prior_kappa, prior_nu : float
        Prior pseudo-counts of the mean and the covariance.
    prior_scale : float
        Prior covariance scale relative to the within-segment noise variance
        (estimated from the median absolute first difference).
    max_run : int
        Truncation of the run-length distribution.
    delay : int
        Delay of the change evidence (see module documentation).
    threshold : float
        Peaks of the change probability above the threshold are change points.
    min_distance : int
        Minimal distance of change points.
    standardize : bool

    Attributes
    ----------
    run_length_posterior_ : array (T, max_run + 1)
    change_probability_ : array (T,)
    map_run_length_ : array (T,)
    """

    def __init__(self, hazard: float = 200.0, model: str = "full", prior_kappa: float = 0.1, prior_nu: float | None = None,
                 prior_scale: float = 1.0, max_run: int = 500, delay: int = 5, threshold: float = 0.5,
                 min_distance: int = 10, standardize: bool = True):
        self.hazard = hazard
        self.model = model
        self.prior_kappa = prior_kappa
        self.prior_nu = prior_nu
        self.prior_scale = prior_scale
        self.max_run = max_run
        self.delay = delay
        self.threshold = threshold
        self.min_distance = min_distance
        self.standardize = standardize

    def _logpred_full(self, x, mu, kappa, nu, Psi):
        n = len(x)
        dof = nu - n + 1
        scale = Psi * ((kappa + 1) / (kappa * dof))[:, None, None]
        L = np.linalg.cholesky(scale)
        d = x - mu
        z = np.linalg.solve(L, d[..., None])[..., 0]
        maha = np.sum(z * z, axis=1)
        logdet = 2 * np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1)
        return (gammaln((dof + n) / 2) - gammaln(dof / 2) - 0.5 * n * np.log(dof * np.pi) - 0.5 * logdet
                - 0.5 * (dof + n) * np.log1p(maha / dof))

    def _logpred_diag(self, x, mu, kappa, alpha, beta):
        dof = 2 * alpha[:, None]
        scale2 = beta * (kappa[:, None] + 1) / (alpha[:, None] * kappa[:, None])
        d = x - mu
        return np.sum(gammaln((dof + 1) / 2) - gammaln(dof / 2) - 0.5 * np.log(dof * np.pi * scale2)
                      - 0.5 * (dof + 1) * np.log1p(d * d / (dof * scale2)), axis=1)

    def _segment(self, X):
        A = X
        if self.standardize:
            sd = A.std(0)
            A = (A - A.mean(0)) / np.where(sd < 1e-12, 1.0, sd)
        T, n = A.shape
        R = int(self.max_run)
        logH = np.log(1.0 / self.hazard)
        log1mH = np.log1p(-1.0 / self.hazard)
        # prior scale: the within-segment noise variance, estimated robustly
        # from first differences (the global variance would include the
        # between-segment variation and blur the evidence of changes)
        dif = np.diff(A, axis=0)
        mad = np.median(np.abs(dif - np.median(dif, axis=0)), axis=0) / 0.6745
        var0 = np.maximum((mad / np.sqrt(2)) ** 2, 1e-3 * np.var(A, axis=0)) * self.prior_scale + 1e-6
        k0 = float(self.prior_kappa)
        mu0 = np.zeros(n)
        if self.model == "full":
            nu0 = float(self.prior_nu if self.prior_nu is not None else n + 2)
            Psi0 = np.diag(var0) * (nu0 - n - 1 if nu0 > n + 1 else 1.0)
            mu, kappa, nu, Psi = mu0[None], np.array([k0]), np.array([nu0]), Psi0[None]
        elif self.model == "diag":
            a0 = float(self.prior_nu / 2 if self.prior_nu is not None else 1.0)
            b0 = var0 * a0
            mu, kappa, alpha, beta = mu0[None], np.array([k0]), np.array([a0]), b0[None]
        else:
            raise ValueError("model must be 'full' or 'diag'")
        logR = np.array([0.0])
        post = np.zeros((T, R + 1))
        for t in range(T):
            x = A[t]
            if self.model == "full":
                lp = self._logpred_full(x, mu, kappa, nu, Psi)
            else:
                lp = self._logpred_diag(x, mu, kappa, alpha, beta)
            growth = logR + lp + log1mH
            cp = _logsumexp(logR + lp + logH)
            logR = np.r_[cp, growth]
            logR -= _logsumexp(logR)
            # parameter update (new run starts from the prior)
            if self.model == "full":
                d = x - mu
                Psi_new = Psi + (kappa / (kappa + 1))[:, None, None] * np.einsum("ri,rj->rij", d, d)
                mu_new = (kappa[:, None] * mu + x) / (kappa + 1)[:, None]
                mu = np.vstack([mu0[None], mu_new])
                kappa = np.r_[k0, kappa + 1]
                nu = np.r_[nu0, nu + 1]
                Psi = np.concatenate([Psi0[None], Psi_new])
            else:
                d = x - mu
                beta_new = beta + (kappa / (kappa + 1))[:, None] * d * d / 2
                mu_new = (kappa[:, None] * mu + x) / (kappa + 1)[:, None]
                mu = np.vstack([mu0[None], mu_new])
                kappa = np.r_[k0, kappa + 1]
                alpha = np.r_[a0, alpha + 0.5]
                beta = np.vstack([b0[None], beta_new])
            if len(logR) > R + 1:
                logR = logR[: R + 1]
                logR -= _logsumexp(logR)
                mu, kappa = mu[: R + 1], kappa[: R + 1]
                if self.model == "full":
                    nu, Psi = nu[: R + 1], Psi[: R + 1]
                else:
                    alpha, beta = alpha[: R + 1], beta[: R + 1]
            post[t, : len(logR)] = np.exp(logR)
        self.run_length_posterior_ = post
        self.map_run_length_ = post.argmax(1)
        # a run of length r after observing x_t started at sample t - r + 1:
        # the evidence that a segment starts at s is P(r_{s+d-1} = d)
        d = int(np.clip(self.delay, 1, R))
        cpp = np.zeros(T)
        for s in range(1, T - d + 1):
            cpp[s] = post[s + d - 1, d]
        self.change_probability_ = cpp
        peaks, _ = find_peaks(np.r_[0, cpp, 0], height=self.threshold, distance=max(1, self.min_distance))
        cps = peaks - 1
        cps = cps[(cps > 0) & (cps < T)]
        return Segmentation(cps, T, scores=cpp[cps], meta={"method": "BOCPD", "model": self.model})

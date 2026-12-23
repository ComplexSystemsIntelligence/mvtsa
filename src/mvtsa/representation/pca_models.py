"""Latent-variable models of (segments of) multivariate time series.

* :class:`PCAModel` -- principal component analysis with the Hotelling
  :math:`T^2` and :math:`Q` (squared prediction error) statistics, their
  control limits and variable contributions;
* :class:`PPCAModel` -- probabilistic PCA (Tipping and Bishop, 1999), the
  local model of the fuzzy segmentation of Abonyi et al. (2005);
* :class:`RecursivePCA` -- exponentially weighted (recursive) covariance
  with a variable, Fortescue-type forgetting factor, the engine of the
  on-line segmentation of Dobos and Abonyi (2012);
* :func:`select_dpca_lag` -- lag selection for dynamic PCA (Ku et al., 1995);
* PCA similarity factors: Krzanowski (1979), eigenvalue-weighted
  (Johannesmeyer 1999; Singhal and Seborg 2002), Eros (Yang and Shahabi,
  2004), principal angles and Grassmann distances.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .._base import as_series
from ..preprocessing import dynamize

__all__ = [
    "resolve_n_components",
    "covariance",
    "PCAModel",
    "PPCAModel",
    "RecursivePCA",
    "select_dpca_lag",
    "krzanowski_similarity",
    "lambda_similarity",
    "eros_similarity",
    "eros_weights",
    "principal_angles",
    "grassmann_distance",
    "chordal_distance",
    "mean_distance_similarity",
]


def resolve_n_components(eigenvalues: np.ndarray, n_components) -> int:
    """Number of retained components.

    ``n_components`` may be an int, a float in (0, 1) (fraction of explained
    variance), ``"kaiser"`` (eigenvalues above the mean) or ``None`` (all).
    """
    lam = np.clip(np.asarray(eigenvalues, float), 0.0, None)
    n = len(lam)
    if n_components is None:
        return n
    if isinstance(n_components, str):
        if n_components == "kaiser":
            return max(1, int(np.sum(lam > lam.mean())))
        raise ValueError(f"unknown n_components rule {n_components!r}")
    if isinstance(n_components, float) and 0.0 < n_components < 1.0:
        tot = lam.sum()
        if tot <= 0:
            return 1
        cum = np.cumsum(lam) / tot
        return int(min(n, np.searchsorted(cum, n_components - 1e-12) + 1))
    k = int(n_components)
    if not 1 <= k <= n:
        raise ValueError(f"n_components={n_components} out of range 1..{n}")
    return k


def covariance(X: np.ndarray, center: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Mean and (population, ddof=0) covariance of the rows of ``X``.

    With ``center=False`` the second moment about the origin is returned
    (the mean is reported as zero)."""
    A = np.asarray(X, float)
    mu = A.mean(0) if center else np.zeros(A.shape[1])
    D = A - mu
    return mu, D.T @ D / max(len(A), 1)


def _eigh_desc(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lam, U = np.linalg.eigh((S + S.T) / 2.0)
    order = np.argsort(lam)[::-1]
    lam = np.clip(lam[order], 0.0, None)
    U = U[:, order]
    # deterministic sign: largest-magnitude loading positive
    idx = np.argmax(np.abs(U), axis=0)
    U = U * np.sign(U[idx, np.arange(U.shape[1])] + 1e-300)
    return lam, U


class PCAModel:
    """Principal component model with monitoring statistics.

    Parameters
    ----------
    n_components : int, float or str
        Retained components (see :func:`resolve_n_components`).
    center : bool
        Subtract the mean before the eigen-decomposition. With ``False`` the
        model describes the data about the origin, which makes the
        :math:`T^2` statistic sensitive to the drift of the operating point.
    scale : bool
        Divide every variable by its standard deviation (correlation PCA).
    lags : int
        Number of lags: if positive, the model is a dynamic PCA model fitted
        to the lag-extended matrix (:func:`mvtsa.preprocessing.dynamize`).

    Attributes
    ----------
    mean_, scale_ : arrays (n,)
    eigenvalues_ : array (n,)
        All eigenvalues of the covariance matrix, in decreasing order.
    components_ : array (n, p)
        Loadings: the retained eigenvectors as columns.
    n_components_ : int
    explained_variance_ratio_ : array (p,)

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> t = rng.normal(size=(200, 1))
    >>> X = np.hstack([t, 2 * t, -t]) + 0.01 * rng.normal(size=(200, 3))
    >>> PCAModel(0.99).fit(X).n_components_
    1
    """

    def __init__(self, n_components=0.95, center: bool = True, scale: bool = False, lags: int = 0):
        self.n_components = n_components
        self.center = center
        self.scale = scale
        self.lags = lags

    def _prep(self, X):
        A = as_series(X)
        if self.lags:
            A = dynamize(A, self.lags)
        return A

    def fit(self, X, y=None):
        A = self._prep(X)
        self.n_samples_ = len(A)
        self.mean_ = A.mean(0) if self.center else np.zeros(A.shape[1])
        sd = A.std(0) if self.scale else np.ones(A.shape[1])
        self.scale_ = np.where(sd < 1e-12, 1.0, sd)
        Z = (A - self.mean_) / self.scale_
        S = Z.T @ Z / max(len(Z), 1)
        self.covariance_ = S
        lam, U = _eigh_desc(S)
        self.eigenvalues_ = lam
        self.n_components_ = resolve_n_components(lam, self.n_components)
        self.components_ = U[:, : self.n_components_]
        self.all_components_ = U
        tot = lam.sum()
        self.explained_variance_ratio_ = lam[: self.n_components_] / tot if tot > 0 else np.zeros(self.n_components_)
        return self

    def _z(self, X, prepared=False):
        A = X if prepared else self._prep(X)
        return (A - self.mean_) / self.scale_

    def transform(self, X) -> np.ndarray:
        """Scores ``(T', p)``."""
        return self._z(X) @ self.components_

    def reconstruct(self, X) -> np.ndarray:
        """Reconstruction in the original units (of the possibly lagged matrix)."""
        Z = self._z(X)
        return (Z @ self.components_ @ self.components_.T) * self.scale_ + self.mean_

    def q_statistic(self, X) -> np.ndarray:
        """Squared prediction error :math:`Q(t)=\\lVert z_t-UU^{\\mathsf T}z_t\\rVert^2`."""
        Z = self._z(X)
        R = Z - Z @ self.components_ @ self.components_.T
        return np.einsum("ij,ij->i", R, R)

    def t2_statistic(self, X, scaled: bool = True) -> np.ndarray:
        """Hotelling :math:`T^2`. With ``scaled=False`` the unscaled squared
        norm of the scores is returned (the form used by Bankó, 2015)."""
        S = self.transform(X)
        if not scaled:
            return np.einsum("ij,ij->i", S, S)
        lam = self._score_variances()
        return np.einsum("ij,ij->i", S / lam, S)

    def _score_variances(self) -> np.ndarray:
        """Variances of the scores with a floor relative to the largest one."""
        lam = self.eigenvalues_
        return np.maximum(lam[: self.n_components_], 1e-12 * (float(np.max(lam)) or 1.0))

    def contributions(self, X, statistic: str = "Q") -> np.ndarray:
        """Contribution of every variable to :math:`Q` or :math:`T^2` at every
        sample (columns refer to the possibly lagged variables)."""
        Z = self._z(X)
        if statistic.upper() == "Q":
            R = Z - Z @ self.components_ @ self.components_.T
            return R**2
        lam = self._score_variances()
        S = Z @ self.components_
        return Z * ((S / lam) @ self.components_.T)

    def control_limits(self, alpha: float = 0.01) -> tuple[float, float]:
        """Upper control limits of :math:`T^2` (F distribution) and :math:`Q`
        (Jackson and Mudholkar, 1979) at significance ``alpha``."""
        N, p = max(self.n_samples_, 3), self.n_components_
        if N > p + 1:
            t2 = p * (N - 1) * (N + 1) / (N * (N - p)) * stats.f.ppf(1 - alpha, p, N - p)
        else:  # pragma: no cover - degenerate
            t2 = stats.chi2.ppf(1 - alpha, p)
        rest = self.eigenvalues_[p:]
        th1, th2, th3 = (float(np.sum(rest**k)) for k in (1, 2, 3))
        if th1 <= 1e-15:
            q = 0.0
        else:
            h0 = 1.0 - 2.0 * th1 * th3 / (3.0 * th2**2) if th2 > 0 else 1.0
            h0 = h0 if abs(h0) > 1e-6 else 1e-6
            c = stats.norm.ppf(1 - alpha)
            val = c * np.sqrt(2 * th2 * h0**2) / th1 + 1 + th2 * h0 * (h0 - 1) / th1**2
            q = th1 * max(val, 1e-12) ** (1.0 / h0)
        return float(t2), float(q)

    def similarity(self, other: PCAModel, kind: str = "krzanowski") -> float:
        """PCA similarity factor between two fitted models (see
        :func:`krzanowski_similarity`, :func:`lambda_similarity`)."""
        if kind == "krzanowski":
            return krzanowski_similarity(self.components_, other.components_)
        if kind == "lambda":
            return lambda_similarity(self.components_, self.eigenvalues_, other.components_, other.eigenvalues_)
        if kind == "eros":
            return eros_similarity(self.all_components_, other.all_components_,
                                   eros_weights([self.eigenvalues_, other.eigenvalues_]))
        raise ValueError(f"unknown similarity {kind!r}")


class PPCAModel:
    """Probabilistic PCA (Tipping and Bishop, 1999).

    The data are modelled as :math:`x = W y + \\mu + \\varepsilon` with
    :math:`y\\sim N(0,I_q)` and :math:`\\varepsilon\\sim N(0,\\sigma^2 I)`, so
    :math:`x\\sim N(\\mu, C)` with :math:`C = WW^{\\mathsf T}+\\sigma^2 I`.
    The maximum likelihood solution uses the leading eigenvectors of the
    (weighted) sample covariance and the mean of the discarded eigenvalues.
    """

    def __init__(self, n_components: int = 1):
        self.n_components = n_components

    def fit(self, X, weights=None, y=None):
        A = as_series(X)
        w = np.ones(len(A)) if weights is None else np.asarray(weights, float)
        sw = w.sum()
        if sw <= 0:
            raise ValueError("weights must have a positive sum")
        mu = (w[:, None] * A).sum(0) / sw
        D = A - mu
        S = (w[:, None] * D).T @ D / sw
        lam, U = _eigh_desc(S)
        n = A.shape[1]
        q = min(int(self.n_components), n - 1) if n > 1 else 0
        sigma2 = float(lam[q:].mean()) if q < n else 1e-6
        sigma2 = max(sigma2, 1e-9 * max(lam[0], 1.0))
        W = U[:, :q] * np.sqrt(np.maximum(lam[:q] - sigma2, 0.0))
        self.mean_, self.W_, self.sigma2_ = mu, W, sigma2
        self.eigenvalues_, self.components_ = lam, U[:, :q]
        self.covariance_model_ = W @ W.T + sigma2 * np.eye(n)
        return self

    def logpdf(self, X) -> np.ndarray:
        """Log-density of every row of ``X`` under the fitted model."""
        A = as_series(X)
        C = self.covariance_model_
        sign, logdet = np.linalg.slogdet(C)
        D = A - self.mean_
        sol = np.linalg.solve(C, D.T).T
        maha = np.einsum("ij,ij->i", D, sol)
        return -0.5 * (A.shape[1] * np.log(2 * np.pi) + logdet + maha)

    def q_statistic(self, X) -> np.ndarray:
        D = as_series(X) - self.mean_
        R = D - D @ self.components_ @ self.components_.T
        return np.einsum("ij,ij->i", R, R)


class RecursivePCA:
    """Recursive (exponentially weighted) PCA with a variable forgetting factor.

    The mean and covariance are updated sample by sample,

    .. math::
        d_t = x_t-\\mu_{t-1},\\quad \\mu_t=\\mu_{t-1}+(1-\\lambda_t)d_t,\\quad
        \\Sigma_t=\\lambda_t\\bigl(\\Sigma_{t-1}+(1-\\lambda_t)d_td_t^{\\mathsf T}\\bigr),

    so that a covariance matrix -- and a PCA model -- is available at every
    sampling time. With ``variable=True`` the forgetting factor follows the
    constant-information principle of Fortescue, Kershenbaum and Ydstie
    (1981): a sample that the current model explains badly (large
    Mahalanobis distance :math:`m_t` of :math:`d_t`) shortens the memory,

    .. math:: \\lambda_t = \\operatorname{clip}\\bigl(1-(1-\\lambda_0)\\,m_t/n,\\;\\lambda_{\\min},\\;\\lambda_{\\max}\\bigr),

    which lets the model adapt quickly after a change of the operating range
    (Dobos and Abonyi, 2012).

    Parameters
    ----------
    forgetting : float
        Nominal forgetting factor :math:`\\lambda_0` (memory about
        :math:`1/(1-\\lambda_0)` samples).
    variable : bool
        Use the variable forgetting factor.
    lambda_min, lambda_max : float
        Bounds of the variable forgetting factor.
    n_components : int or float
        Retained components of the current model.
    lags : int
        Dynamic PCA: the updates use lag-extended samples.
    """

    def __init__(self, forgetting: float = 0.99, variable: bool = True, lambda_min: float = 0.9,
                 lambda_max: float = 0.9999, n_components=0.95, lags: int = 0, ridge: float = 1e-6):
        self.forgetting = forgetting
        self.variable = variable
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.n_components = n_components
        self.lags = lags
        self.ridge = ridge

    def initialize(self, X):
        """Initialize the recursion from a block of data."""
        A = as_series(X)
        if self.lags:
            A = dynamize(A, self.lags)
        self.mean_, self.cov_ = covariance(A)
        self._buffer = list(as_series(X)[-self.lags:]) if self.lags else []
        self.n_seen_ = len(A)
        self.lambda_ = self.forgetting
        return self

    def _augment(self, x):
        if not self.lags:
            return x
        self._buffer.append(x)
        if len(self._buffer) > self.lags + 1:
            self._buffer.pop(0)
        if len(self._buffer) < self.lags + 1:
            return None
        return np.concatenate(self._buffer[::-1])

    def update(self, x) -> float:
        """Update with one sample; returns the forgetting factor used."""
        z = self._augment(np.asarray(x, float).ravel())
        if z is None:
            return 1.0
        if not hasattr(self, "mean_"):
            self.mean_, self.cov_ = z.copy(), np.eye(len(z)) * self.ridge
            self.n_seen_ = 0
        d = z - self.mean_
        lam = self.forgetting
        if self.variable and self.n_seen_ > len(z):
            S = self.cov_ + self.ridge * np.eye(len(z)) * max(np.trace(self.cov_) / len(z), 1e-12)
            m = float(d @ np.linalg.solve(S, d))
            lam = float(np.clip(1.0 - (1.0 - self.forgetting) * m / len(z), self.lambda_min, self.lambda_max))
        self.mean_ = self.mean_ + (1.0 - lam) * d
        self.cov_ = lam * (self.cov_ + (1.0 - lam) * np.outer(d, d))
        self.n_seen_ += 1
        self.lambda_ = lam
        return lam

    def model(self) -> tuple[np.ndarray, np.ndarray]:
        """Current eigenvalues and retained loadings ``(n, p)``."""
        lam, U = _eigh_desc(self.cov_)
        p = resolve_n_components(lam, self.n_components)
        return lam, U[:, :p]


def select_dpca_lag(X, max_lag: int = 5, method: str = "drop", ratio: float = 8.0, threshold: float = 1e-2) -> int:
    """Number of lags of dynamic PCA.

    ``method="drop"`` (default): the smallest eigenvalue of the covariance of
    the lag-extended, standardized data measures how exactly the best linear
    relation among the lagged variables holds. A lag that completes a
    dynamic relation decreases it by orders of magnitude, a superfluous lag
    only slightly; the selected lag is the last one at which the smallest
    eigenvalue (relative to the largest) drops by more than ``ratio``.

    ``method="ku"``: the procedure of Ku, Storer and Georgakis (1995). For
    ``l = 0, 1, ...`` the number of (near-)zero eigenvalues ``r(l)`` (below
    ``threshold`` times the largest) counts the linear relations; the number
    of new relations is :math:`r_{new}(l) = r(l) - \\sum_{i<l}(l-i+1)\\,r_{new}(i)`
    and the lag is increased until no new relation appears. Slow dynamics
    and step-like inputs create approximate relations that this count is
    sensitive to.

    Examples
    --------
    >>> from mvtsa.datasets import make_dynamic_switching
    >>> [select_dpca_lag(make_dynamic_switching(order, random_state=1)[0][:300]) for order in (1, 2)]
    [1, 2]
    """
    A = as_series(X)
    A = (A - A.mean(0)) / np.where(A.std(0) < 1e-12, 1.0, A.std(0))
    if method == "drop":
        smallest = []
        for lag in range(max_lag + 1):
            lam = np.clip(np.linalg.eigvalsh(np.cov(dynamize(A, lag).T)), 0, None)
            smallest.append(max(lam[0], 1e-300) / max(lam[-1], 1e-300))     # eigvalsh: ascending
        smallest = np.asarray(smallest)
        drops = smallest[:-1] / smallest[1:]            # factor of decrease of lam_min/lam_max
        big = np.flatnonzero(drops > ratio)
        return int(big[-1] + 1) if big.size else 0
    if method != "ku":
        raise ValueError("method must be 'drop' or 'ku'")
    r_new: list[int] = []
    for lag in range(max_lag + 1):
        lam = np.clip(np.linalg.eigvalsh(np.cov(dynamize(A, lag).T))[::-1], 0, None)
        r = int(np.sum(lam < threshold * lam[0]))
        new = r - sum((lag - i + 1) * r_new[i] for i in range(lag))
        r_new.append(new)
        if lag > 0 and new <= 0:
            return lag - 1
    return max_lag


def krzanowski_similarity(U1: np.ndarray, U2: np.ndarray) -> float:
    """Krzanowski's PCA similarity factor (1979):
    :math:`s_{PCA}=\\frac1p\\operatorname{tr}(U_1^{\\mathsf T}U_2U_2^{\\mathsf T}U_1)
    =\\frac1p\\sum_{i,j}\\cos^2\\Theta_{ij}`, in [0, 1]. Subspaces of different
    dimension are compared over the smaller one."""
    U1, U2 = np.atleast_2d(U1), np.atleast_2d(U2)
    if U1.shape[0] != U2.shape[0]:
        U1, U2 = U1.T, U2.T
    p = min(U1.shape[1], U2.shape[1])
    M = U1.T @ U2
    return float(np.clip(np.sum(M**2) / p, 0.0, 1.0)) if p else 1.0


def lambda_similarity(U1, lam1, U2, lam2) -> float:
    """Eigenvalue-weighted PCA similarity factor (Johannesmeyer, 1999;
    Singhal and Seborg, 2002)."""
    U1, U2 = np.atleast_2d(U1), np.atleast_2d(U2)
    p = min(U1.shape[1], U2.shape[1])
    l1, l2 = np.asarray(lam1, float)[:p], np.asarray(lam2, float)[:p]
    C2 = (U1[:, :p].T @ U2[:, :p]) ** 2
    num = float(np.sum(np.outer(l1, l2) * C2))
    den = float(np.sum(l1 * l2))
    return float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 0.0


def eros_weights(eigenvalue_list) -> np.ndarray:
    """Eros weights (Yang and Shahabi, 2004): the normalized eigenvalue
    profiles averaged over a learning set, renormalized to sum to one."""
    L = np.array([np.clip(np.asarray(v, float), 0, None) for v in eigenvalue_list])
    L = L / np.maximum(L.sum(1, keepdims=True), 1e-300)
    w = L.mean(0)
    return w / max(w.sum(), 1e-300)


def eros_similarity(U1, U2, weights=None) -> float:
    """Eros, the extended Frobenius norm similarity of Yang and Shahabi (2004):
    :math:`\\sum_i w_i\\lvert\\cos\\Theta_i\\rvert` over corresponding
    eigenvectors."""
    U1, U2 = np.atleast_2d(U1), np.atleast_2d(U2)
    k = min(U1.shape[1], U2.shape[1])
    w = np.full(k, 1.0 / k) if weights is None else np.asarray(weights, float)[:k]
    w = w / max(w.sum(), 1e-300)
    c = np.abs(np.einsum("ij,ij->j", U1[:, :k], U2[:, :k]))
    return float(np.clip(np.sum(w * c), 0.0, 1.0))


def principal_angles(U1, U2) -> np.ndarray:
    """Principal angles (radians, increasing) between the column spaces of
    ``U1`` and ``U2`` (orthonormalized internally)."""
    Q1, _ = np.linalg.qr(np.atleast_2d(U1))
    Q2, _ = np.linalg.qr(np.atleast_2d(U2))
    s = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return np.arccos(np.clip(s, -1.0, 1.0))


def grassmann_distance(U1, U2) -> float:
    """Geodesic (arc-length) distance on the Grassmann manifold:
    :math:`\\sqrt{\\sum_i\\theta_i^2}`."""
    th = principal_angles(U1, U2)
    return float(np.sqrt(np.sum(th**2)))


def chordal_distance(U1, U2) -> float:
    """Projection (chordal) distance :math:`\\sqrt{\\sum_i\\sin^2\\theta_i}`.
    For subspaces of equal dimension :math:`p` it equals
    :math:`\\sqrt{p\\,(1-s_{PCA})}`, a metric version of Krzanowski's factor."""
    th = principal_angles(U1, U2)
    return float(np.sqrt(np.sum(np.sin(th) ** 2)))


def mean_distance_similarity(mu1, mu2, cov) -> float:
    """Distance similarity factor of Singhal and Seborg (2005): the
    probability that the Mahalanobis distance between the means is exceeded
    under a standard normal reference, :math:`2(1-\\Phi(\\Delta))`."""
    d = np.asarray(mu1, float) - np.asarray(mu2, float)
    C = np.atleast_2d(cov) + 1e-9 * np.eye(len(d))
    delta = float(np.sqrt(max(d @ np.linalg.solve(C, d), 0.0)))
    return float(2.0 * (1.0 - stats.norm.cdf(delta)))

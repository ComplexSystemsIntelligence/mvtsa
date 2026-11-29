"""Segment cost functions.

A cost function measures how badly a simple model describes the samples
``X[a:b]`` of a segment; a segmentation minimizes the sum of the segment
costs. Every cost is fitted once to the whole series (precomputing
cumulative sums where possible) and then answers ``error(a, b)`` queries,
so that the search algorithms of :mod:`mvtsa.segmentation.search` can be
combined freely with every cost.

The PCA costs implement the multivariate segmentation of Abonyi, Feil,
Németh and Árva (2005) as used by Bankó (2015): the :math:`Q` cost
measures the change of the correlation structure, the (unscaled)
:math:`T^2` cost the variation inside the principal subspace, i.e. the
drift of the operating point. With ``lags > 0`` they become the dynamic
PCA costs of Bankó, Dobos and Abonyi (2011).
"""

from __future__ import annotations

import numpy as np

from .._base import as_series
from ..preprocessing import dynamize
from ..representation.pca_models import resolve_n_components

__all__ = [
    "BaseCost",
    "CostL2",
    "CostL1",
    "CostNormal",
    "CostLinear",
    "CostAR",
    "CostPCA",
    "CostKernel",
    "CostRegression",
    "get_cost",
    "COSTS",
]


class BaseCost:
    """Interface: ``fit(X)`` then ``error(a, b)`` for the samples ``X[a:b]``.

    Attributes
    ----------
    min_size : int
        Smallest segment for which the cost is meaningful.
    """

    min_size: int = 2
    name: str = "base"

    def fit(self, X):
        self.X_ = as_series(X)
        self.n_samples_ = self.X_.shape[0]
        return self

    def error(self, a: int, b: int) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def sum_of_costs(self, change_points, n_samples: int | None = None) -> float:
        T = self.n_samples_ if n_samples is None else n_samples
        b = [0, *list(change_points), T]
        return float(sum(self.error(b[i], b[i + 1]) for i in range(len(b) - 1)))

    def n_params(self) -> int:
        """Number of free parameters of one segment model (for BIC/MDL penalties)."""
        return self.X_.shape[1]

    def get_params(self, deep=True):
        import inspect

        sig = inspect.signature(type(self).__init__)
        return {k: getattr(self, k) for k in sig.parameters if k != "self"}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self

    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"


def _cum(A):
    out = np.zeros((A.shape[0] + 1, *A.shape[1:]))
    np.cumsum(A, axis=0, out=out[1:])
    return out


class CostL2(BaseCost):
    """Sum of squared deviations from the segment mean (piecewise constant
    model). :math:`O(n)` per query via cumulative sums."""

    name = "l2"
    min_size = 1

    def __init__(self):
        pass

    def fit(self, X):
        super().fit(X)
        self._s1 = _cum(self.X_)
        self._s2 = _cum(self.X_**2)
        return self

    def error(self, a, b):
        n = b - a
        if n <= 0:
            return 0.0
        s1 = self._s1[b] - self._s1[a]
        s2 = self._s2[b] - self._s2[a]
        return float(np.sum(s2 - s1**2 / n))


class CostL1(BaseCost):
    """Sum of absolute deviations from the segment median (robust to outliers)."""

    name = "l1"
    min_size = 1

    def __init__(self):
        pass

    def error(self, a, b):
        if b - a <= 0:
            return 0.0
        S = self.X_[a:b]
        return float(np.abs(S - np.median(S, axis=0)).sum())


class CostNormal(BaseCost):
    """Gaussian negative log-likelihood with segment-wise mean and full
    covariance, :math:`(b-a)\\log\\det\\hat\\Sigma_{ab}` (up to constants).
    Detects changes of the mean, of the variances and of the correlations.

    Parameters
    ----------
    ridge : float
        Relative diagonal regularization of the covariance estimates.
    """

    name = "normal"

    def __init__(self, ridge: float = 1e-3):
        self.ridge = ridge

    def fit(self, X):
        super().fit(X)
        n = self.X_.shape[1]
        self.min_size = max(2, n + 1)
        self._s1 = _cum(self.X_)
        self._s2 = _cum(np.einsum("ti,tj->tij", self.X_, self.X_))
        g = np.cov(self.X_.T).reshape(n, n) if self.n_samples_ > 1 else np.eye(n)
        self._reg = self.ridge * max(np.trace(g) / n, 1e-12) * np.eye(n)
        return self

    def error(self, a, b):
        m = b - a
        if m <= 1:
            return 0.0
        s1 = self._s1[b] - self._s1[a]
        S = (self._s2[b] - self._s2[a]) / m - np.outer(s1, s1) / m**2
        sign, logdet = np.linalg.slogdet(S + self._reg)
        return float(m * logdet)

    def n_params(self):
        n = self.X_.shape[1]
        return n + n * (n + 1) // 2


class CostLinear(BaseCost):
    """Residual sum of squares of a straight line fitted to every variable
    against time (piecewise linear approximation, PLA; Keogh and Pazzani,
    1998). :math:`O(n)` per query."""

    name = "linear"
    min_size = 2

    def __init__(self):
        pass

    def fit(self, X):
        super().fit(X)
        t = np.arange(self.n_samples_, dtype=float)
        self._st = _cum(t)
        self._stt = _cum(t * t)
        self._sx = _cum(self.X_)
        self._stx = _cum(t[:, None] * self.X_)
        self._sxx = _cum(self.X_**2)
        return self

    def error(self, a, b):
        m = b - a
        if m <= 2:
            return 0.0
        st, stt = self._st[b] - self._st[a], self._stt[b] - self._stt[a]
        sx, stx, sxx = self._sx[b] - self._sx[a], self._stx[b] - self._stx[a], self._sxx[b] - self._sxx[a]
        vt = stt - st * st / m
        cxt = stx - st * sx / m
        vx = sxx - sx * sx / m
        rss = vx - (cxt**2 / vt if vt > 0 else 0.0)
        return float(np.sum(np.maximum(rss, 0.0)))

    def n_params(self):
        return 2 * self.X_.shape[1]


class CostAR(BaseCost):
    """Residual sum of squares of autoregressive models of the given
    ``order`` fitted to every variable inside the segment (detects changes
    of the dynamics of univariate signals)."""

    name = "ar"

    def __init__(self, order: int = 2):
        self.order = order

    def fit(self, X):
        super().fit(X)
        self.min_size = 2 * self.order + 2
        return self

    def error(self, a, b):
        p = self.order
        if b - a <= p + 1:
            return 0.0
        S = self.X_[a:b]
        tot = 0.0
        for j in range(S.shape[1]):
            y = S[p:, j]
            Phi = np.column_stack([S[p - k - 1:len(S) - k - 1, j] for k in range(p)] + [np.ones(len(y))])
            coef, *_ = np.linalg.lstsq(Phi, y, rcond=None)
            r = y - Phi @ coef
            tot += float(r @ r)
        return tot

    def n_params(self):
        return (self.order + 1) * self.X_.shape[1]


class CostPCA(BaseCost):
    """Principal component analysis based homogeneity cost.

    For the samples of a segment a local PCA model with :math:`p` components
    is fitted; with :math:`\\lambda_1\\ge\\dots\\ge\\lambda_n` the eigenvalues
    of the segment covariance,

    * ``statistic="Q"``: :math:`\\sum_{t\\in S}Q(t)=\\lvert S\\rvert\\sum_{i>p}\\lambda_i`,
      the reconstruction error outside the principal subspace (change of the
      correlation structure);
    * ``statistic="T2"``: :math:`\\sum_{t\\in S}T^2(t)=\\lvert S\\rvert\\sum_{i\\le p}\\lambda_i`
      with the unscaled :math:`T^2` of Bankó (2015), the variation inside the
      subspace (drift of the operating point);
    * ``statistic="both"``: their sum, which equals the L2 cost.

    Parameters
    ----------
    n_components : int, float or str
        Retained components (fixed number, or a variance fraction resolved on
        the whole series and then kept fixed for every segment). For
        ``statistic="Q"`` at most ``n - 1`` components are kept, since the Q
        cost of the full model is zero.
    statistic : {"Q", "T2", "both"}
    lags : int
        Dynamic PCA (Bankó, Dobos and Abonyi, 2011): the costs are computed
        on the lag-extended matrix; segment ``[a, b)`` uses the lagged rows
        whose current sample lies in ``[a, b)``.
    aggregate : {"sum", "mean"}
        ``"mean"`` divides by the segment length (equation 3.1 of Bankó,
        2015); ``"sum"`` keeps costs additive.
    scale : bool
        Standardize the variables of the whole series first.
    """

    name = "pca"

    def __init__(self, n_components=0.95, statistic: str = "Q", lags: int = 0, aggregate: str = "sum",
                 scale: bool = True):
        self.n_components = n_components
        self.statistic = statistic
        self.lags = lags
        self.aggregate = aggregate
        self.scale = scale

    def fit(self, X):
        super().fit(X)
        Z = self.X_
        if self.scale:
            sd = Z.std(0)
            Z = (Z - Z.mean(0)) / np.where(sd < 1e-12, 1.0, sd)
        if self.lags:
            Z = dynamize(Z, self.lags)
        self.Z_ = Z
        n = Z.shape[1]
        self._s1 = _cum(Z)
        self._s2 = _cum(np.einsum("ti,tj->tij", Z, Z))
        lam = np.clip(np.linalg.eigvalsh(np.cov(Z.T).reshape(n, n))[::-1], 0, None)
        if self.statistic not in ("Q", "T2", "both"):
            raise ValueError("statistic must be 'Q', 'T2' or 'both'")
        self.p_ = resolve_n_components(lam, self.n_components)
        if self.statistic == "Q" and n > 1 and self.p_ >= n:
            # with every component retained the Q cost vanishes for every
            # segment; a variance fraction of switching correlation structures
            # often resolves to all components, so the residual keeps one
            self.p_ = n - 1
        self.min_size = max(2, self.p_ + 1)
        return self

    def _rows(self, a, b):
        L = int(self.lags)
        return max(a - L, 0), max(b - L, 0)

    def segment_eigenvalues(self, a, b) -> np.ndarray:
        ra, rb = self._rows(a, b)
        m = rb - ra
        n = self.Z_.shape[1]
        if m <= 1:
            return np.zeros(n)
        s1 = self._s1[rb] - self._s1[ra]
        S = (self._s2[rb] - self._s2[ra]) / m - np.outer(s1, s1) / m**2
        return np.clip(np.linalg.eigvalsh((S + S.T) / 2)[::-1], 0.0, None)

    def error(self, a, b):
        ra, rb = self._rows(a, b)
        m = rb - ra
        if m <= 1:
            return 0.0
        lam = self.segment_eigenvalues(a, b)
        p = self.p_
        if self.statistic == "Q":
            v = lam[p:].sum()
        elif self.statistic == "T2":
            v = lam[:p].sum()
        else:
            v = lam.sum()
        return float(v if self.aggregate == "mean" else m * v)

    def segment_model(self, a, b):
        """Mean, loadings ``(n', p)`` and eigenvalues of the segment model."""
        ra, rb = self._rows(a, b)
        S = self.Z_[ra:rb]
        mu = S.mean(0)
        C = np.cov((S - mu).T, bias=True).reshape(S.shape[1], S.shape[1])
        lam, U = np.linalg.eigh((C + C.T) / 2)
        o = np.argsort(lam)[::-1]
        return mu, U[:, o[: self.p_]], np.clip(lam[o], 0, None)

    def n_params(self):
        n = self.Z_.shape[1]
        return n + n * self.p_


class CostKernel(BaseCost):
    """Kernel cost (Harchaoui and Cappé, 2007; Arlot, Celisse and Harchaoui,
    2019): dispersion of the segment in the feature space of a kernel,
    :math:`\\sum_{i\\in S}k_{ii}-\\frac1{\\lvert S\\rvert}\\sum_{i,j\\in S}k_{ij}`.
    Detects changes of the whole distribution, not only of the mean.

    Parameters
    ----------
    kernel : {"rbf", "linear", "cosine"}
    gamma : float, optional
        RBF bandwidth parameter; default: inverse of the median squared
        distance (median heuristic).
    approx : {"auto", "exact", "rff"}
        ``"rff"`` uses ``n_features`` random Fourier features (Rahimi and Recht,
        2007) and the L2 cost in that space (linear memory); ``"auto"`` switches
        to it above 6000 samples.
    """

    name = "kernel"
    min_size = 2

    def __init__(self, kernel: str = "rbf", gamma: float | None = None, approx: str = "auto", n_features: int = 300,
                 random_state=0):
        self.kernel = kernel
        self.gamma = gamma
        self.approx = approx
        self.n_features = n_features
        self.random_state = random_state

    def fit(self, X):
        super().fit(X)
        A = self.X_
        T = len(A)
        if self.kernel == "rbf":
            gamma = self.gamma
            if gamma is None:
                rng = np.random.default_rng(self.random_state)
                idx = rng.choice(T, size=min(T, 500), replace=False)
                S = A[idx]
                d2 = ((S[:, None, :] - S[None, :, :]) ** 2).sum(-1)
                med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
                gamma = 1.0 / med
            self.gamma_ = gamma
        use_rff = self.kernel == "rbf" and (self.approx == "rff" or (self.approx == "auto" and T > 6000))
        self.use_rff_ = use_rff
        if use_rff:
            rng = np.random.default_rng(self.random_state)
            W = rng.normal(scale=np.sqrt(2 * self.gamma_), size=(A.shape[1], self.n_features))
            b = rng.uniform(0, 2 * np.pi, self.n_features)
            F = np.sqrt(2.0 / self.n_features) * np.cos(A @ W + b)
            self._l2 = CostL2().fit(F)
            return self
        if self.kernel == "rbf":
            sq = (A**2).sum(1)
            K = np.exp(-self.gamma_ * np.maximum(sq[:, None] + sq[None, :] - 2 * A @ A.T, 0.0))
        elif self.kernel == "linear":
            K = A @ A.T
        elif self.kernel == "cosine":
            nrm = np.linalg.norm(A, axis=1)
            nrm = np.where(nrm < 1e-12, 1.0, nrm)
            K = (A / nrm[:, None]) @ (A / nrm[:, None]).T
        else:
            raise ValueError(f"unknown kernel {self.kernel!r}")
        C = np.zeros((T + 1, T + 1))
        C[1:, 1:] = K.cumsum(0).cumsum(1)
        self._C = C
        self._diag = _cum(np.diag(K))
        return self

    def error(self, a, b):
        if b - a <= 0:
            return 0.0
        if self.use_rff_:
            return self._l2.error(a, b)
        C = self._C
        block = C[b, b] - C[a, b] - C[b, a] + C[a, a]
        return float(self._diag[b] - self._diag[a] - block / (b - a))


class CostRegression(BaseCost):
    """Model-based cost: residual sum of squares of a linear regression of
    the ``targets`` on the ``inputs`` inside the segment.

    Segments become operating ranges in which one linear input--output model
    is valid: the energy-targeting segmentation of Abonyi, Kulcsár, Balaton
    and Nagy (2014), where key energy indicators are regressed on the load,
    and the detection of changes of the linear input--output relationship
    behind model predictive controllers (Dobos, 2015).

    Parameters
    ----------
    targets, inputs : sequences of column indices
    intercept : bool
    ridge : float
        Ridge regularization of the normal equations.
    """

    name = "regression"

    def __init__(self, targets=(0,), inputs=None, intercept: bool = True, ridge: float = 1e-8):
        self.targets = targets
        self.inputs = inputs
        self.intercept = intercept
        self.ridge = ridge

    def fit(self, X):
        super().fit(X)
        A = self.X_
        tg = list(np.atleast_1d(self.targets))
        inp = [j for j in range(A.shape[1]) if j not in tg] if self.inputs is None else list(np.atleast_1d(self.inputs))
        Phi = A[:, inp]
        if self.intercept:
            Phi = np.column_stack([Phi, np.ones(len(A))])
        Y = A[:, tg]
        self._p = Phi.shape[1]
        self.min_size = self._p + 2
        self._PP = _cum(np.einsum("ti,tj->tij", Phi, Phi))
        self._PY = _cum(np.einsum("ti,tj->tij", Phi, Y))
        self._YY = _cum((Y**2).sum(1))
        self.targets_, self.inputs_ = tg, inp
        return self

    def coefficients(self, a, b) -> np.ndarray:
        PP = self._PP[b] - self._PP[a]
        PY = self._PY[b] - self._PY[a]
        return np.linalg.solve(PP + self.ridge * np.eye(self._p), PY)

    def error(self, a, b):
        if b - a <= self._p:
            return 0.0
        PP = self._PP[b] - self._PP[a]
        PY = self._PY[b] - self._PY[a]
        YY = self._YY[b] - self._YY[a]
        coef = np.linalg.solve(PP + self.ridge * np.eye(self._p), PY)
        rss = YY - 2 * np.sum(coef * PY) + np.sum(coef * (PP @ coef))
        return float(max(rss, 0.0))

    def n_params(self):
        return self._p * len(self.targets_)


COSTS = {
    "l2": CostL2,
    "l1": CostL1,
    "normal": CostNormal,
    "linear": CostLinear,
    "pla": CostLinear,
    "ar": CostAR,
    "pca": CostPCA,
    "pca_q": lambda **kw: CostPCA(statistic="Q", **kw),
    "pca_t2": lambda **kw: CostPCA(statistic="T2", **kw),
    "dpca_q": lambda lags=2, **kw: CostPCA(statistic="Q", lags=lags, **kw),
    "dpca_t2": lambda lags=2, **kw: CostPCA(statistic="T2", lags=lags, **kw),
    "kernel": CostKernel,
    "rbf": CostKernel,
    "regression": CostRegression,
}


def get_cost(cost, **kwargs) -> BaseCost:
    """Return a cost object from a name (see ``COSTS``) or pass an instance through."""
    if isinstance(cost, BaseCost):
        return cost
    if isinstance(cost, str):
        key = cost.lower()
        if key not in COSTS:
            raise ValueError(f"unknown cost {cost!r}; choose from {sorted(COSTS)}")
        return COSTS[key](**kwargs)
    if hasattr(cost, "error") and hasattr(cost, "fit"):
        return cost
    raise TypeError("cost must be a name or a cost object")

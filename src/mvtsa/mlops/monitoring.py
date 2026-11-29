"""Data contracts, drift monitoring and model cards.

A deployed segmenter or regime model is only valid while the process
behaves as in its training data. Process monitoring has the right tools for
watching that: the :math:`T^2` and :math:`Q` statistics of a PCA model with
their control limits, and the Krzanowski similarity of the PCA model of
recent data to the reference model (the same statistics that drive the
segmentation methods of the package). :class:`DriftMonitor` combines them
with distribution tests of features and of the segment durations.

* :class:`DataContract` -- schema checks of incoming data (shape, names,
  missing values, ranges, constant channels, sampling irregularities);
* :class:`DriftMonitor` -- batch-wise drift statistics and alerts;
* :func:`model_card` -- a Markdown model card (purpose, data, parameters,
  metrics, limitations) in the spirit of Mitchell et al. (2019).
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .._base import as_series
from ..representation.pca_models import PCAModel

__all__ = ["DataContract", "DriftMonitor", "population_stability_index", "model_card"]


@dataclass
class DataContract:
    """Expected properties of input data.

    Parameters
    ----------
    n_variables : int, optional
    names : list of str, optional
    min_length : int
    allow_nan : bool
    ranges : dict name/index -> (low, high), optional
    max_constant_fraction : float
        Maximal fraction of constant (frozen sensor) channels.
    """

    n_variables: int | None = None
    names: list | None = None
    min_length: int = 2
    allow_nan: bool = False
    ranges: dict = field(default_factory=dict)
    max_constant_fraction: float = 0.0

    @classmethod
    def infer(cls, X, names=None, margin: float = 0.25) -> DataContract:
        """Contract inferred from reference data (ranges widened by ``margin``
        of the observed span)."""
        A = as_series(X, allow_nan=True)
        lo, hi = np.nanmin(A, 0), np.nanmax(A, 0)
        span = hi - lo
        rng = {i: (float(lo[i] - margin * span[i]), float(hi[i] + margin * span[i])) for i in range(A.shape[1])}
        return cls(A.shape[1], list(names) if names is not None else None, 2, bool(np.isnan(A).any()), rng)

    def check(self, X, names=None) -> dict:
        """Validate ``X``; returns ``{"valid": bool, "violations": [...]}``."""
        v = []
        try:
            A = as_series(X, allow_nan=True)
        except Exception as exc:  # noqa: BLE001
            return {"valid": False, "violations": [f"not a 2-D numeric array: {exc}"]}
        if self.n_variables is not None and A.shape[1] != self.n_variables:
            v.append(f"expected {self.n_variables} variables, got {A.shape[1]}")
        if self.names is not None and names is not None and list(names) != list(self.names):
            v.append("variable names differ from the contract")
        if A.shape[0] < self.min_length:
            v.append(f"series shorter than {self.min_length}")
        nan = np.isnan(A)
        if nan.any() and not self.allow_nan:
            v.append(f"{int(nan.sum())} missing values")
        for k, (lo, hi) in self.ranges.items():
            j = int(k) if not isinstance(k, str) or k.isdigit() else (self.names or []).index(k)
            if j < A.shape[1]:
                col = A[:, j]
                bad = np.sum((col < lo) | (col > hi))
                if bad:
                    v.append(f"variable {k}: {int(bad)} values outside [{lo:.4g}, {hi:.4g}]")
        const = np.nanstd(A, 0) < 1e-12
        if const.mean() > self.max_constant_fraction:
            v.append(f"constant channels: {np.flatnonzero(const).tolist()}")
        return {"valid": not v, "violations": v}


def population_stability_index(reference, current, bins: int = 10) -> float:
    """Population stability index of a univariate feature (bins: reference
    quantiles). Rule of thumb: < 0.1 stable, 0.1--0.25 moderate, > 0.25 shift."""
    r, c = np.asarray(reference, float).ravel(), np.asarray(current, float).ravel()
    edges = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pr = np.histogram(r, edges)[0] / len(r) + 1e-6
    pc = np.histogram(c, edges)[0] / len(c) + 1e-6
    return float(np.sum((pc - pr) * np.log(pc / pr)))


class DriftMonitor:
    """Batch-wise drift monitoring against reference data.

    For every new batch it reports

    * the fraction of samples beyond the :math:`T^2` and :math:`Q` control
      limits of the reference PCA model (expected: ``alpha``);
    * the Krzanowski similarity of the batch PCA model to the reference model;
    * the largest per-variable Kolmogorov--Smirnov statistic and PSI;
    * optionally the KS statistic of the segment durations of a segmenter.

    An alert is raised when an exceedance rate is more than ``factor`` times
    ``alpha``, the similarity is below ``similarity_threshold``, or a PSI
    exceeds 0.25.

    Parameters
    ----------
    n_components : int or float
    alpha : float
    similarity_threshold : float
    factor : float
    segmenter : segmenter, optional
    """

    def __init__(self, n_components=0.9, alpha: float = 0.01, similarity_threshold: float = 0.8, factor: float = 5.0,
                 segmenter=None):
        self.n_components = n_components
        self.alpha = alpha
        self.similarity_threshold = similarity_threshold
        self.factor = factor
        self.segmenter = segmenter

    def fit(self, X):
        A = as_series(X)
        self.reference_ = A
        self.model_ = PCAModel(self.n_components, scale=True).fit(A)
        self.limits_ = self.model_.control_limits(self.alpha)
        if self.segmenter is not None:
            self.ref_durations_ = self.segmenter.segment(A).lengths
        self.history_ = []
        return self

    def update(self, batch) -> dict:
        B = as_series(batch)
        t2 = self.model_.t2_statistic(B)
        q = self.model_.q_statistic(B)
        r_t2 = float(np.mean(t2 > self.limits_[0]))
        r_q = float(np.mean(q > self.limits_[1]))
        bm = PCAModel(self.model_.n_components_, scale=True).fit(B) if len(B) > B.shape[1] else None
        sim = self.model_.similarity(bm) if bm is not None else np.nan
        ks = [stats.ks_2samp(self.reference_[:, j], B[:, j]).statistic for j in range(B.shape[1])]
        psi = [population_stability_index(self.reference_[:, j], B[:, j]) for j in range(B.shape[1])]
        rep = {"time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "n": len(B),
               "t2_exceedance": r_t2, "q_exceedance": r_q, "similarity": float(sim),
               "max_ks": float(max(ks)), "max_psi": float(max(psi)), "worst_variable": int(np.argmax(psi))}
        if self.segmenter is not None and len(B) > 10:
            d = self.segmenter.segment(B).lengths
            rep["duration_ks"] = float(stats.ks_2samp(self.ref_durations_, d).statistic) if len(d) > 1 else np.nan
        alerts = []
        if r_t2 > self.factor * self.alpha:
            alerts.append("T2 exceedance")
        if r_q > self.factor * self.alpha:
            alerts.append("Q exceedance (correlation structure changed)")
        if np.isfinite(sim) and sim < self.similarity_threshold:
            alerts.append("PCA model similarity below threshold")
        if max(psi) > 0.25:
            alerts.append(f"distribution shift of variable {int(np.argmax(psi))}")
        rep["alerts"] = alerts
        rep["drift"] = bool(alerts)
        self.history_.append(rep)
        return rep

    def report(self):
        """History of the batch reports as a pandas DataFrame."""
        import pandas as pd

        return pd.DataFrame(self.history_)


def model_card(model, name: str = "mvtsa model", purpose: str = "", data_description: str = "",
               metrics: dict | None = None, limitations: str = "", path=None) -> str:
    """Markdown model card of an mvtsa model (written to ``path`` if given)."""
    from .config import to_config
    from .registry import _versions

    try:
        cfg = to_config(model)
        params = "\n".join(f"| `{k}` | `{v}` |" for k, v in cfg["params"].items())
        cls = cfg["class"]
    except Exception:  # noqa: BLE001
        params, cls = "", type(model).__name__
    mt = "\n".join(f"| {k} | {v:.4g} |" for k, v in (metrics or {}).items())
    ver = ", ".join(f"{k} {v}" for k, v in _versions().items())
    text = f"""# Model card: {name}

*Generated {(_dt.date.today()).isoformat()} with {ver}.*

## Model
**Class:** `{cls}`

| Parameter | Value |
|---|---|
{params}

## Intended use
{purpose or "Not specified."}

## Data
{data_description or "Not specified."}

## Evaluation
| Metric | Value |
|---|---|
{mt}

## Limitations and monitoring
{limitations or "Validity is limited to the operating ranges represented in the training data. Monitor the T2/Q "
 "exceedance rates and the PCA model similarity of new data with mvtsa.mlops.DriftMonitor."}
"""
    if path is not None:
        from pathlib import Path

        Path(path).write_text(text)
    return text

"""Validation without ground truth, statistical comparison and benchmarking.

* :func:`segmentation_stability` -- how stable are the change points under
  resampling, noise and parameter perturbation? Returns a boundary frequency
  profile and a stability score;
* :func:`clustering_stability` -- mean pairwise ARI of clusterings of
  bootstrap subsamples (Ben-Hur, Elisseeff and Guyon, 2002);
* :func:`sensitivity` -- result of a method as one parameter varies;
* :func:`friedman_nemenyi` and :func:`wilcoxon_holm` -- ranks, critical
  difference and pairwise tests of several methods over several data sets
  (Demšar, 2006; Benavoli, Corani and Mangili, 2016);
* :class:`Benchmark` -- methods x data sets x metrics, with timing, into a
  tidy pandas table;
* :func:`grid_search_segmenter` -- parameter search with supervised
  (ground truth) or unsupervised (stability) criteria.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable

import numpy as np

from .._base import as_series, check_random_state

__all__ = ["segmentation_stability", "clustering_stability", "sensitivity", "friedman_nemenyi", "wilcoxon_holm",
           "Benchmark", "grid_search_segmenter"]


def segmentation_stability(segmenter, X, n_runs: int = 20, noise: float = 0.05, block: float | None = 0.9,
                           bandwidth: float | None = None, random_state=None) -> dict:
    """Stability of a segmentation under perturbations.

    Every run adds Gaussian noise of relative level ``noise`` (times the
    standard deviation of every variable) and, if ``block`` is given,
    segments a random contiguous block of that fraction of the series
    (change points are mapped back to global time). The *boundary
    frequency* at ``t`` is the fraction of runs with a change point within
    ``bandwidth`` samples of ``t``.

    Returns a dict with ``frequency`` (T,), the reference segmentation on the
    clean data, the ``support`` of each of its change points (frequency at
    the change point) and the mean support as ``stability``.
    """
    from ..segmentation.consensus import boundary_agreement

    A = as_series(X)
    T = A.shape[0]
    rng = check_random_state(random_state)
    h = max(2.0, 0.01 * T) if bandwidth is None else bandwidth
    ref = segmenter.segment(A)
    runs = []
    sd = A.std(0)
    for _ in range(n_runs):
        B = A + noise * sd * rng.normal(size=A.shape)
        off = 0
        if block:
            L = int(block * T)
            off = int(rng.integers(0, T - L + 1))
            B = B[off: off + L]
        s = segmenter.segment(B)
        runs.append(np.asarray(s.change_points) + off)
    freq = boundary_agreement(runs, T, h)
    support = freq[ref.change_points] if len(ref.change_points) else np.array([])
    return {"frequency": freq, "reference": ref, "support": support,
            "stability": float(support.mean()) if len(support) else 1.0, "runs": runs}


def clustering_stability(clusterer, data, n_runs: int = 10, fraction: float = 0.8, random_state=None) -> float:
    """Mean pairwise ARI of clusterings of random subsamples, compared on
    the objects they share."""
    from sklearn.base import clone
    from sklearn.metrics import adjusted_rand_score

    from .._base import as_collection

    C = as_collection(data)
    rng = check_random_state(random_state)
    n = len(C)
    m = max(2, int(fraction * n))
    res = []
    for _ in range(n_runs):
        idx = np.sort(rng.choice(n, m, replace=False))
        try:
            est = clone(clusterer)
        except Exception:  # noqa: BLE001 - not a scikit-learn estimator
            import copy

            est = copy.deepcopy(clusterer)
        lab = np.full(n, -1)
        lab[idx] = est.fit_predict([C[i] for i in idx])
        res.append(lab)
    scores = []
    for a, b in itertools.combinations(res, 2):
        both = (a >= 0) & (b >= 0)
        if both.sum() > 1:
            scores.append(adjusted_rand_score(a[both], b[both]))
    return float(np.mean(scores)) if scores else 1.0


def sensitivity(factory: Callable, param: str, values, X, score: Callable | None = None) -> list[dict]:
    """Run ``factory(**{param: v})`` for every value and record the number of
    segments, the change points and an optional ``score(segmentation)``."""
    out = []
    for v in values:
        t0 = time.perf_counter()
        seg = factory(**{param: v}).segment(X)
        r = {param: v, "n_segments": seg.n_segments, "change_points": seg.change_points.tolist(),
             "time": time.perf_counter() - t0}
        if score is not None:
            r["score"] = float(score(seg))
        out.append(r)
    return out


def friedman_nemenyi(scores, higher_is_better: bool = True, alpha: float = 0.05) -> dict:
    """Friedman test and Nemenyi critical difference.

    ``scores`` is a pandas DataFrame with data sets as rows and methods as
    columns. Returns the average ranks, the Friedman statistic and p-value,
    and the critical difference of the average ranks (Demšar, 2006)."""
    from scipy import stats

    S = scores.to_numpy(float)
    N, k = S.shape
    R = np.array([stats.rankdata(-r if higher_is_better else r) for r in S])
    avg = R.mean(0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(avg**2) - k * (k + 1) ** 2 / 4)
    p = 1 - stats.chi2.cdf(chi2, k - 1) if k > 1 else 1.0
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2) if k > 1 else 0.0
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    import pandas as pd

    return {"ranks": pd.Series(avg, index=scores.columns).sort_values(), "statistic": float(chi2), "p_value": float(p),
            "critical_difference": float(cd), "n_datasets": N}


def wilcoxon_holm(scores, alpha: float = 0.05):
    """Pairwise Wilcoxon signed-rank tests with Holm's correction; returns a
    pandas DataFrame (method_a, method_b, p_value, p_holm, significant)."""
    import pandas as pd
    from scipy import stats

    cols = list(scores.columns)
    rows = []
    for a, b in itertools.combinations(cols, 2):
        d = scores[a].to_numpy(float) - scores[b].to_numpy(float)
        p = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(scores[a], scores[b], zero_method="zsplit").pvalue)
        rows.append({"method_a": a, "method_b": b, "p_value": p})
    df = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    m = len(df)
    adj = np.minimum(1.0, np.maximum.accumulate([(m - i) * p for i, p in enumerate(df["p_value"])]))
    df["p_holm"] = adj
    df["significant"] = df["p_holm"] < alpha
    return df


class Benchmark:
    """Systematic comparison of methods on data sets.

    Parameters
    ----------
    methods : dict name -> factory
        A factory returns a fresh method object (e.g. a segmenter class with
        bound parameters: ``lambda: PCASegmenter(n_segments=4)``).
    datasets : dict name -> (data, truth)
        For segmentation: ``(X, change_points)``; for clustering:
        ``(collection, labels)``.
    task : {"segmentation", "clustering"}
    metrics : list of callables, optional
        ``metric(truth, result) -> dict or float``; defaults:
        :func:`evaluate_segmentation` or :func:`clustering_scores`.

    Examples
    --------
    >>> from mvtsa.datasets import make_piecewise_stationary
    >>> from mvtsa.segmentation import BottomUp, PELT
    >>> data = {"toy": make_piecewise_stationary(3, 100, 2, random_state=0)[:2]}
    >>> res = Benchmark({"bu": lambda: BottomUp("l2", n_segments=3), "pelt": lambda: PELT("l2")}, data).run()
    >>> sorted(res["method"].unique())
    ['bu', 'pelt']
    """

    def __init__(self, methods: dict, datasets: dict, task: str = "segmentation", metrics=None):
        self.methods = methods
        self.datasets = datasets
        self.task = task
        self.metrics = metrics

    def run(self, verbose: bool = False):
        import pandas as pd

        from .clustering_metrics import clustering_scores
        from .segmentation_metrics import evaluate_segmentation

        rows = []
        for dname, (data, truth) in self.datasets.items():
            for mname, factory in self.methods.items():
                t0 = time.perf_counter()
                row = {"dataset": dname, "method": mname}
                try:
                    obj = factory()
                    if self.task == "segmentation":
                        res = obj.segment(data)
                        n = as_series(data).shape[0]
                        metric_list = self.metrics or [lambda t, r, n=n: evaluate_segmentation(t, r, n)]
                    else:
                        res = obj.fit_predict(data)
                        metric_list = self.metrics or [clustering_scores]
                    row["time"] = time.perf_counter() - t0
                    for f in metric_list:
                        v = f(truth, res)
                        if isinstance(v, dict):
                            row.update({k: val for k, val in v.items() if np.isscalar(val)})
                        else:
                            row[getattr(f, "__name__", "score")] = v
                except Exception as exc:  # noqa: BLE001 - a failing method is recorded, the run continues
                    row["time"] = time.perf_counter() - t0
                    row["error"] = repr(exc)
                if verbose:
                    print(row)
                rows.append(row)
        self.results_ = pd.DataFrame(rows)
        return self.results_

    def pivot(self, metric: str = "f1"):
        """Data sets x methods table of one metric (input of the statistical tests)."""
        return self.results_.pivot(index="dataset", columns="method", values=metric)


def grid_search_segmenter(factory: Callable, grid: dict, data, criterion: str = "covering", n_jobs: int | None = None,
                          stability_runs: int = 10):
    """Grid search of segmenter parameters.

    Parameters
    ----------
    factory : callable
        ``factory(**params)`` returns a segmenter.
    grid : dict name -> list of values
    data : list of (X, change_points) pairs (supervised), or a single series
        (unsupervised, ``criterion="stability"``).
    criterion : str
        A key of :func:`evaluate_segmentation` (``"covering"``, ``"f1"``...)
        averaged over the data sets, or ``"stability"``.

    Returns
    -------
    best_params : dict
    results : pandas.DataFrame
    """
    import pandas as pd

    from .segmentation_metrics import evaluate_segmentation

    keys = list(grid)
    combos = [dict(zip(keys, v, strict=True)) for v in itertools.product(*(grid[k] for k in keys))]

    def evaluate(params):
        if criterion == "stability":
            res = segmentation_stability(factory(**params), data, n_runs=stability_runs, random_state=0)
            return {**params, "score": res["stability"]}
        vals = []
        for X, cps in data:
            seg = factory(**params).segment(X)
            vals.append(evaluate_segmentation(cps, seg, as_series(X).shape[0])[criterion])
        return {**params, "score": float(np.mean(vals))}

    if n_jobs and n_jobs != 1:
        from joblib import Parallel, delayed

        rows = Parallel(n_jobs=n_jobs)(delayed(evaluate)(p) for p in combos)
    else:
        rows = [evaluate(p) for p in combos]
    df = pd.DataFrame(rows).sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    best = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in ((k, df.iloc[0][k]) for k in keys)}
    return best, df

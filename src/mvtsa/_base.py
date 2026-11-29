"""Core data conventions of mvtsa.

A multivariate time series is a 2-D array ``X`` of shape ``(T, n)``: rows are
time samples, columns are variables (the notation of the book, ``X`` with
elements ``x_j(t)``). A univariate series may be given as a 1-D array; it is
treated as ``(T, 1)``. A *collection* is a list of such arrays, possibly of
different lengths; a 3-D array ``(N, T, n)`` and a pandas data frame are
accepted wherever a collection is expected.

A segmentation of a series of length ``T`` is represented by the sorted
*change points* ``0 < t_1 < ... < t_{c-1} < T``: the start indices of the
second, third, ... segment. Segment ``i`` is the half-open index range
``[t_{i-1}, t_i)`` with ``t_0 = 0`` and ``t_c = T``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "as_series",
    "as_collection",
    "check_random_state",
    "Segmentation",
    "BaseSegmenter",
]


def as_series(X: Any, *, dtype=float, name: str = "X", allow_nan: bool = False) -> np.ndarray:
    """Return ``X`` as a 2-D float array ``(T, n)``.

    Accepts lists, 1-D or 2-D numpy arrays and pandas objects. A 1-D input
    becomes a single column.

    >>> as_series([1, 2, 3]).shape
    (3, 1)
    """
    if hasattr(X, "to_numpy"):
        X = X.to_numpy()
    A = np.asarray(X, dtype=dtype)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D (time x variables), got shape {A.shape}")
    if A.shape[0] == 0:
        raise ValueError(f"{name} is empty")
    if not allow_nan and not np.all(np.isfinite(A)):
        raise ValueError(f"{name} contains NaN or infinite values; see mvtsa.preprocessing.fill_missing")
    return A


def as_collection(data: Any, *, dtype=float, allow_nan: bool = False) -> list[np.ndarray]:
    """Return a collection of series as a list of ``(T_i, n)`` arrays.

    ``data`` may be a list of arrays (of possibly different lengths), a 3-D
    array ``(N, T, n)``, a 2-D array ``(N, T)`` of univariate series, or a
    single 2-D series (which then becomes a collection of one).

    >>> [x.shape for x in as_collection(np.zeros((4, 10)))]
    [(10, 1), (10, 1), (10, 1), (10, 1)]
    """
    if hasattr(data, "to_numpy") and not isinstance(data, list | tuple):
        data = data.to_numpy()
    if isinstance(data, np.ndarray):
        if data.ndim == 3:
            return [as_series(x, dtype=dtype, allow_nan=allow_nan) for x in data]
        if data.ndim == 2:
            return [as_series(x, dtype=dtype, allow_nan=allow_nan) for x in data]
        if data.ndim == 1 and data.dtype != object:
            return [as_series(data, dtype=dtype, allow_nan=allow_nan)]
    if isinstance(data, Iterable):
        out = [as_series(x, dtype=dtype, allow_nan=allow_nan) for x in data]
        if not out:
            raise ValueError("empty collection")
        n = {x.shape[1] for x in out}
        if len(n) > 1:
            raise ValueError(f"all series of a collection must have the same number of variables, got {sorted(n)}")
        return out
    raise TypeError(f"cannot interpret {type(data).__name__} as a collection of time series")


def check_random_state(seed) -> np.random.Generator:
    """Return a numpy ``Generator`` from ``None``, an int or a generator."""
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, np.random.RandomState):
        return np.random.default_rng(seed.randint(0, 2**31 - 1))
    return np.random.default_rng(seed)


def _clean_change_points(cps: Iterable[int], n_samples: int) -> np.ndarray:
    a = np.unique(np.asarray(list(cps), dtype=int))
    a = a[(a > 0) & (a < n_samples)]
    return a


@dataclass
class Segmentation:
    """A segmentation of one series.

    Parameters
    ----------
    change_points : array of int
        Sorted start indices of the 2nd, 3rd, ... segment (``0 < t < T``).
    n_samples : int
        Length ``T`` of the segmented series.
    labels : array of int, optional
        State (regime) label of each segment; segments with the same label
        belong to the same state.
    memberships : array (T, c), optional
        Fuzzy memberships of the samples in the segments (fuzzy segmentation).
    scores : array, optional
        Method-specific score of each change point (e.g. merge cost,
        change probability, classification score).
    cost : float, optional
        Total cost of the segmentation (cost-based methods).
    meta : dict
        Method name, parameters and other diagnostics.

    Examples
    --------
    >>> s = Segmentation([3, 7], 10)
    >>> s.segments
    [(0, 3), (3, 7), (7, 10)]
    >>> s.to_labels().tolist()
    [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
    """

    change_points: np.ndarray
    n_samples: int
    labels: np.ndarray | None = None
    memberships: np.ndarray | None = None
    scores: np.ndarray | None = None
    cost: float | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.n_samples = int(self.n_samples)
        self.change_points = _clean_change_points(self.change_points, self.n_samples)
        if self.labels is not None:
            self.labels = np.asarray(self.labels, dtype=int)
            if len(self.labels) != self.n_segments:
                raise ValueError("labels must have one entry per segment")
        if self.scores is not None:
            self.scores = np.asarray(self.scores, dtype=float)

    # ------------------------------------------------------------------ basic views
    @property
    def n_segments(self) -> int:
        return len(self.change_points) + 1

    @property
    def bounds(self) -> np.ndarray:
        """``[0, t_1, ..., t_{c-1}, T]``."""
        return np.concatenate([[0], self.change_points, [self.n_samples]]).astype(int)

    @property
    def segments(self) -> list[tuple[int, int]]:
        """List of half-open ``(start, stop)`` index ranges."""
        b = self.bounds
        return [(int(b[i]), int(b[i + 1])) for i in range(len(b) - 1)]

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.bounds)

    def __len__(self) -> int:
        return self.n_segments

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return iter(self.segments)

    def __repr__(self) -> str:
        cps = self.change_points.tolist()
        if len(cps) > 8:
            cps = cps[:4] + ["..."] + cps[-3:]
        method = self.meta.get("method", "")
        m = f", method={method!r}" if method else ""
        return f"Segmentation(n_segments={self.n_segments}, n_samples={self.n_samples}, change_points={cps}{m})"

    # ------------------------------------------------------------------ conversions
    def to_labels(self, states: bool = False) -> np.ndarray:
        """Label of every sample: its segment index, or its state if ``states``."""
        idx = np.repeat(np.arange(self.n_segments), self.lengths)
        if states:
            if self.labels is None:
                raise ValueError("this segmentation has no state labels")
            return self.labels[idx]
        return idx

    @classmethod
    def from_labels(cls, labels: Sequence[int], **kwargs) -> Segmentation:
        """Build a segmentation from a per-sample label sequence.

        Every run of equal labels becomes a segment; the run labels become
        the state labels.

        >>> Segmentation.from_labels([0, 0, 1, 1, 0]).labels.tolist()
        [0, 1, 0]
        """
        lab = np.asarray(labels)
        if lab.ndim != 1 or len(lab) == 0:
            raise ValueError("labels must be a non-empty 1-D sequence")
        cps = np.flatnonzero(lab[1:] != lab[:-1]) + 1
        starts = np.concatenate([[0], cps])
        _, states = np.unique(lab[starts], return_inverse=True)
        return cls(cps, len(lab), labels=states, **kwargs)

    def to_ruptures(self) -> list[int]:
        """Breakpoints in the ``ruptures`` convention (the end ``T`` included)."""
        return [*self.change_points.tolist(), self.n_samples]

    @classmethod
    def from_ruptures(cls, bkps: Sequence[int], **kwargs) -> Segmentation:
        bk = list(bkps)
        n = int(bk[-1])
        return cls(bk[:-1], n, **kwargs)

    def to_frame(self, X: np.ndarray | None = None, names: Sequence[str] | None = None):
        """One row per segment: start, stop, length, state and (if ``X`` is given)
        the mean of every variable."""
        import pandas as pd

        rows = []
        for i, (a, b) in enumerate(self.segments):
            r: dict[str, Any] = {"segment": i, "start": a, "stop": b, "length": b - a}
            if self.labels is not None:
                r["state"] = int(self.labels[i])
            rows.append(r)
        df = pd.DataFrame(rows)
        if X is not None:
            A = as_series(X)
            nm = list(names) if names is not None else [f"x{j}" for j in range(A.shape[1])]
            means = np.array([A[a:b].mean(0) for a, b in self.segments])
            for j, c in enumerate(nm):
                df[f"mean_{c}"] = means[:, j]
        return df

    def to_dict(self) -> dict:
        d = {"change_points": self.change_points.tolist(), "n_samples": self.n_samples}
        if self.labels is not None:
            d["labels"] = self.labels.tolist()
        if self.scores is not None:
            d["scores"] = [float(s) for s in self.scores]
        if self.cost is not None:
            d["cost"] = float(self.cost)
        if self.meta:
            d["meta"] = {k: v for k, v in self.meta.items() if isinstance(v, str | int | float | bool | type(None))}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Segmentation:
        return cls(d["change_points"], d["n_samples"], labels=d.get("labels"), scores=d.get("scores"),
                   cost=d.get("cost"), meta=dict(d.get("meta", {})))

    def with_labels(self, labels: Sequence[int]) -> Segmentation:
        """Copy with state labels attached."""
        return Segmentation(self.change_points.copy(), self.n_samples, labels=np.asarray(labels), scores=self.scores,
                            cost=self.cost, memberships=self.memberships, meta=dict(self.meta))

    def shift(self, offset: int, n_samples: int | None = None) -> Segmentation:
        """Change points moved by ``offset`` (used when a method works on a
        lagged or trimmed copy of the series)."""
        n = self.n_samples + offset if n_samples is None else n_samples
        return Segmentation(self.change_points + offset, n, labels=self.labels, scores=self.scores, cost=self.cost,
                            meta=dict(self.meta))


class BaseSegmenter:
    """Common interface of all segmentation methods.

    Subclasses implement ``_segment(X) -> Segmentation``. ``fit`` stores the
    result in ``segmentation_`` and ``change_points_``; ``segment`` returns it.
    Parameters follow the scikit-learn conventions (``get_params``,
    ``set_params``, ``sklearn.base.clone`` work).
    """

    def fit(self, X, y=None):
        A = as_series(X)
        seg = self._segment(A)
        seg.meta.setdefault("method", type(self).__name__)
        self.segmentation_ = seg
        self.change_points_ = seg.change_points
        self.n_samples_ = A.shape[0]
        return self

    def segment(self, X) -> Segmentation:
        """Segment ``X`` and return the :class:`Segmentation`."""
        return self.fit(X).segmentation_

    def fit_predict(self, X, y=None) -> np.ndarray:
        """Per-sample labels: state labels if the method assigns states,
        otherwise segment indices."""
        seg = self.segment(X)
        return seg.to_labels(states=seg.labels is not None)

    def _segment(self, X: np.ndarray) -> Segmentation:  # pragma: no cover - abstract
        raise NotImplementedError

    # scikit-learn style parameter handling without requiring inheritance order
    def get_params(self, deep: bool = True) -> dict:
        import inspect

        sig = inspect.signature(type(self).__init__)
        out = {}
        for name, p in sig.parameters.items():
            if name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            val = getattr(self, name, p.default)
            out[name] = val
            if deep and hasattr(val, "get_params") and not isinstance(val, type):
                for k, v in val.get_params(deep=True).items():
                    out[f"{name}__{k}"] = v
        return out

    def set_params(self, **params):
        nested: dict[str, dict] = {}
        for k, v in params.items():
            if "__" in k:
                head, tail = k.split("__", 1)
                nested.setdefault(head, {})[tail] = v
            else:
                setattr(self, k, v)
        for head, sub in nested.items():
            getattr(self, head).set_params(**sub)
        return self

    def __repr__(self) -> str:
        import inspect

        sig = inspect.signature(type(self).__init__)
        parts = []
        for name, p in sig.parameters.items():
            if name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            val = getattr(self, name, p.default)
            if p.default is not inspect.Parameter.empty:
                try:
                    if val is p.default or (not isinstance(val, np.ndarray) and val == p.default):
                        continue
                except Exception:  # noqa: BLE001 - comparisons of exotic objects
                    pass
            parts.append(f"{name}={val!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

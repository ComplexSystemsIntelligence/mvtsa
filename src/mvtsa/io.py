"""Import, export and interoperability.

Segmentations and collections are exchanged with pandas, files and the
other Python time series libraries: ruptures (change points), tslearn,
sktime and aeon (3-D arrays), STUMPY (matrix profile), and the companion
packages of the Complex Systems Intelligence group: ``spmviz`` (frequent
sequential patterns of symbolic and episode sequences) and ``fuzzyclust``
(fuzzy clustering of feature representations).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ._base import Segmentation, as_collection, as_series

__all__ = ["from_dataframe", "to_dataframe", "collection_from_long", "to_numpy3d", "from_numpy3d",
           "save_segmentation", "load_segmentation", "from_ruptures", "to_ruptures", "ruptures_segment",
           "to_spmviz", "matrix_profile_stumpy"]


def from_dataframe(df, columns=None, time_column=None):
    """Series ``(T, n)`` and variable names from a wide pandas DataFrame
    (sorted by ``time_column`` if given)."""
    if time_column is not None:
        df = df.sort_values(time_column)
    cols = [c for c in (columns or df.columns) if c != time_column]
    return df[cols].to_numpy(float), cols


def to_dataframe(X, names=None, segmentation: Segmentation | None = None, index=None):
    """Wide DataFrame of a series, optionally with ``segment`` and ``state`` columns."""
    import pandas as pd

    A = as_series(X)
    df = pd.DataFrame(A, columns=names or [f"x{j}" for j in range(A.shape[1])], index=index)
    if segmentation is not None:
        df["segment"] = segmentation.to_labels()
        if segmentation.labels is not None:
            df["state"] = segmentation.to_labels(states=True)
    return df


def collection_from_long(df, id_column: str, time_column: str | None = None, value_columns=None, label_column=None):
    """Collection from a long table (one row per sample, ``id_column`` per
    series); returns ``(collection, labels or None, ids)``."""
    vals = value_columns or [c for c in df.columns if c not in (id_column, time_column, label_column)]
    coll, labels, ids = [], [], []
    for key, g in df.groupby(id_column, sort=False):
        if time_column is not None:
            g = g.sort_values(time_column)
        coll.append(g[vals].to_numpy(float))
        ids.append(key)
        if label_column is not None:
            labels.append(g[label_column].iloc[0])
    return coll, (np.array(labels) if label_column else None), ids


def to_numpy3d(collection, layout: str = "NTC", length: int | None = None, pad: float = np.nan) -> np.ndarray:
    """3-D array of a collection. ``layout="NTC"`` (tslearn) or ``"NCT"``
    (sktime/aeon); shorter series are padded with ``pad`` (NaN) unless
    ``length`` is given, in which case they are resampled."""
    C = as_collection(collection)
    if length is not None:
        from .preprocessing import resample_collection

        A = resample_collection(C, length)
    else:
        L = max(len(x) for x in C)
        A = np.full((len(C), L, C[0].shape[1]), pad)
        for i, x in enumerate(C):
            A[i, : len(x)] = x
    return A if layout == "NTC" else np.transpose(A, (0, 2, 1))


def from_numpy3d(A, layout: str = "NTC") -> list[np.ndarray]:
    """Collection from a 3-D array; trailing all-NaN samples are removed."""
    A = np.asarray(A, float)
    if layout == "NCT":
        A = np.transpose(A, (0, 2, 1))
    out = []
    for x in A:
        ok = ~np.all(np.isnan(x), axis=1)
        last = np.flatnonzero(ok)
        out.append(x[: last[-1] + 1] if len(last) else x[:0])
    return out


def save_segmentation(segmentation: Segmentation, path):
    """Write a segmentation to JSON."""
    Path(path).write_text(json.dumps(segmentation.to_dict(), indent=2))


def load_segmentation(path) -> Segmentation:
    return Segmentation.from_dict(json.loads(Path(path).read_text()))


def from_ruptures(bkps, **kwargs) -> Segmentation:
    """Segmentation from ruptures breakpoints (last element = ``T``)."""
    return Segmentation.from_ruptures(bkps, **kwargs)


def to_ruptures(segmentation: Segmentation) -> list[int]:
    return segmentation.to_ruptures()


def ruptures_segment(X, algorithm: str = "Pelt", model: str = "l2", pen: float | None = None,
                     n_bkps: int | None = None, **kwargs) -> Segmentation:
    """Run a ruptures detector (``pip install ruptures``) and return an mvtsa
    :class:`Segmentation`."""
    import ruptures as rpt

    A = as_series(X)
    algo = getattr(rpt, algorithm)(model=model, **kwargs).fit(A)
    bkps = algo.predict(pen=pen) if n_bkps is None else algo.predict(n_bkps=n_bkps)
    return Segmentation.from_ruptures(bkps, meta={"method": f"ruptures.{algorithm}", "model": model})


def to_spmviz(sequences):
    """Symbol or episode sequences as an ``spmviz.SequenceDatabase``
    (``pip install spmviz``); episodes are replaced by their primitive codes.
    Without spmviz the plain list of symbol lists is returned."""
    seqs = []
    for s in sequences:
        if s and hasattr(s[0], "primitive"):
            seqs.append([e.primitive for e in s])
        else:
            seqs.append(list(s))
    try:
        import spmviz

        return spmviz.SequenceDatabase(seqs)
    except ImportError:
        return seqs


def matrix_profile_stumpy(x, window: int):
    """Matrix profile of a univariate series with STUMPY (``pip install
    stumpy``): ``(profile, index)``."""
    import stumpy

    v = as_series(x)[:, 0]
    mp = stumpy.stump(v, window)
    return mp[:, 0].astype(float), mp[:, 1].astype(int)

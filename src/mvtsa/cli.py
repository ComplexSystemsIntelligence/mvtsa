"""Command line interface.

Examples::

    mvtsa segment data.csv --method pca --param n_segments=5 --out seg.json --plot seg.png
    mvtsa distances collection_dir/ --metric dtw --out D.npy
    mvtsa monitor reference.csv new.csv
    mvtsa info

CSV files are read with pandas (numeric columns are the variables).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

__all__ = ["main"]


def _parse_value(v: str):
    for conv in (int, float):
        try:
            return conv(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if v.lower() == "none":
        return None
    return v


def _read_series(path):
    import pandas as pd

    df = pd.read_csv(path)
    num = df.select_dtypes("number")
    return num.to_numpy(float), list(num.columns)


def _cmd_segment(a):
    from .segmentation import segment

    X, names = _read_series(a.input)
    params = dict(kv.split("=", 1) for kv in a.param)
    seg = segment(X, a.method, **{k: _parse_value(v) for k, v in params.items()})
    out = seg.to_dict()
    print(json.dumps(out))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))
    if a.plot:
        import matplotlib

        matplotlib.use("Agg")
        from .viz import plot_segmentation

        ax = plot_segmentation(X, seg, names=names)
        ax.figure.savefig(a.plot, bbox_inches="tight")
    return 0


def _cmd_distances(a):
    from .distances import pairwise_distances

    files = sorted(Path(a.input).glob("*.csv"))
    C = [_read_series(f)[0] for f in files]
    D = pairwise_distances(C, metric=a.metric, n_jobs=a.n_jobs)
    np.save(a.out, D)
    print(f"{len(files)} series -> {a.out}")
    return 0


def _cmd_monitor(a):
    from .mlops import DriftMonitor

    ref, _ = _read_series(a.reference)
    new, _ = _read_series(a.new)
    rep = DriftMonitor().fit(ref).update(new)
    print(json.dumps(rep, indent=2))
    return 1 if rep["drift"] else 0


def _cmd_info(a):
    from . import __version__
    from ._numba import HAVE_NUMBA
    from .segmentation import SEGMENTERS

    print(f"mvtsa {__version__} (numba acceleration: {'on' if HAVE_NUMBA else 'off'})")
    print("segmentation methods:", ", ".join(sorted(SEGMENTERS)))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mvtsa", description="Multivariate time series analysis")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("segment", help="segment a CSV series")
    s.add_argument("input")
    s.add_argument("--method", default="bottomup")
    s.add_argument("--param", action="append", default=[], help="name=value (repeatable)")
    s.add_argument("--out")
    s.add_argument("--plot")
    s.set_defaults(func=_cmd_segment)
    d = sub.add_parser("distances", help="distance matrix of a folder of CSV series")
    d.add_argument("input")
    d.add_argument("--metric", default="dtw")
    d.add_argument("--n-jobs", type=int, default=None)
    d.add_argument("--out", default="distances.npy")
    d.set_defaults(func=_cmd_distances)
    m = sub.add_parser("monitor", help="drift report of new data against reference data")
    m.add_argument("reference")
    m.add_argument("new")
    m.set_defaults(func=_cmd_monitor)
    i = sub.add_parser("info", help="version and available methods")
    i.set_defaults(func=_cmd_info)
    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

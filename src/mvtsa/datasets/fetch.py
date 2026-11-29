"""Loaders of public archives (downloaded on first use and cached).

* :func:`fetch_ucr_uea` -- any data set of the UCR (univariate) and UEA
  (multivariate) classification archives (Dau et al., 2019; Bagnall et al.,
  2018) from timeseriesclassification.com;
* :func:`fetch_tssb` -- the time series segmentation benchmark of Ermshaus,
  Schäfer and Leser (TSSB; 75 univariate series with annotated change
  points) from its GitHub repository.

Files are stored in ``~/mvtsa_data`` (or ``$MVTSA_DATA``). Network access is
required only for the first call.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

__all__ = ["data_home", "fetch_ucr_uea", "fetch_tssb", "read_ts_file"]

UCR_URL = "https://www.timeseriesclassification.com/aeon-toolkit/{name}.zip"
TSSB_URL = "https://raw.githubusercontent.com/ermshaua/time-series-segmentation-benchmark/main/tssb/datasets/{file}"


def data_home() -> Path:
    p = Path(os.environ.get("MVTSA_DATA", Path.home() / "mvtsa_data"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_ts_file(path):
    """Read a ``.ts`` file of the archives: ``(list_of_series, labels)``."""
    series, labels = [], []
    in_data = False
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("@data"):
            in_data = True
            continue
        if not in_data:
            continue
        parts = line.split(":")
        dims = [np.array([float(v) if v not in ("?", "NaN") else np.nan for v in p.split(",")]) for p in parts[:-1]]
        L = min(len(d) for d in dims)
        series.append(np.column_stack([d[:L] for d in dims]))
        labels.append(parts[-1])
    return series, np.array(labels)


def fetch_ucr_uea(name: str, split: str = "all"):
    """Download (once) and load a UCR/UEA archive data set."""
    home = data_home() / "ucr_uea" / name
    if not home.exists():
        home.mkdir(parents=True)
        with urllib.request.urlopen(UCR_URL.format(name=name), timeout=120) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(home)
    out_s, out_l = [], []
    for sp in (("train", "test") if split == "all" else (split,)):
        f = next(home.rglob(f"{name}_{sp.upper()}.ts"))
        s, lab = read_ts_file(f)
        out_s += s
        out_l += list(lab)
    return out_s, np.array(out_l)


def fetch_tssb(names=None):
    """Download (once) and load TSSB series.

    Returns a dict ``name -> (x, change_points, window)``; ``names`` selects
    series (default: all listed in the benchmark description file)."""
    home = data_home() / "tssb"
    home.mkdir(parents=True, exist_ok=True)
    desc = home / "desc.txt"
    if not desc.exists():
        with urllib.request.urlopen(TSSB_URL.format(file="desc.txt"), timeout=60) as r:
            desc.write_bytes(r.read())
    out = {}
    for row in desc.read_text().splitlines():
        parts = row.split(",")
        name, window, cps = parts[0], int(parts[1]), [int(c) for c in parts[2:]]
        if names is not None and name not in names:
            continue
        f = home / f"{name}.txt"
        if not f.exists():
            with urllib.request.urlopen(TSSB_URL.format(file=f"{name}.txt"), timeout=60) as r:
                f.write_bytes(r.read())
        out[name] = (np.loadtxt(f), np.array(cps), window)
    return out

"""Bundled real data sets (from the UEA & UCR time series archives).

* :func:`load_basic_motions` -- 80 recordings of four activities (standing,
  walking, running, badminton) with a smartwatch accelerometer and
  gyroscope: 6 channels, 100 samples (Clements; Bagnall et al., 2018);
* :func:`load_japanese_vowels` -- 640 utterances of the Japanese vowel /ae/
  by nine speakers, 12 LPC cepstrum coefficients, 7--29 samples (Kudo,
  Toyama and Shimbo, 1999); variable-length multivariate series with a rich
  correlation structure, like the AUSLAN data used to validate CBDTW;
* :func:`load_gunpoint` -- 200 univariate hand trajectories (gun draw vs
  pointing), 150 samples (Ratanamahatana and Keogh, 2005).

The files were converted from the archive distributions redistributed with
the aeon toolkit (BSD 3-clause). Please cite the archives (Bagnall et al.,
2018; Dau et al., 2019) and the original data creators when using them.
"""

from __future__ import annotations

from importlib import resources

import numpy as np

__all__ = ["load_basic_motions", "load_japanese_vowels", "load_gunpoint", "load_bundled"]


def load_bundled(name: str, split: str = "all"):
    """Load a bundled collection: ``(list_of_series, labels)``.

    ``split`` is ``"train"``, ``"test"`` or ``"all"`` (the archive split)."""
    with resources.files("mvtsa.datasets").joinpath(f"data/{name}.npz").open("rb") as f:
        z = np.load(f, allow_pickle=False)
        values, lengths, labels, sp = z["values"].astype(float), z["lengths"], z["labels"], z["split"]
    bounds = np.r_[0, np.cumsum(lengths)]
    series = [values[bounds[i]:bounds[i + 1]] for i in range(len(lengths))]
    mask = np.ones(len(series), bool) if split == "all" else sp == split
    if not mask.any():
        raise ValueError("split must be 'train', 'test' or 'all'")
    labels = labels[mask]
    try:
        labels = labels.astype(int)
    except ValueError:
        pass
    return [s for s, m in zip(series, mask, strict=True) if m], labels


def load_basic_motions(split: str = "all"):
    """BasicMotions: 6-channel activity recordings (see module doc)."""
    return load_bundled("basicmotions", split)


def load_japanese_vowels(split: str = "all"):
    """JapaneseVowels: 12-channel, variable-length speech data."""
    return load_bundled("japanesevowels", split)


def load_gunpoint(split: str = "all"):
    """GunPoint: univariate hand trajectories."""
    return load_bundled("gunpoint", split)

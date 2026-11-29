"""House style of the static figures: palette and small helpers.

The palette is shared with the sister packages of the Complex Systems
Intelligence group (fuzzyclust, graphclust, hatvis, nocad, spmviz): the
colour-blind-safe Okabe--Ito colours for categories (segments, states,
clusters, variables) and Pannon blue for structure.
"""

from __future__ import annotations

import matplotlib.colors as mcolors
import numpy as np
from matplotlib import pyplot as plt

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442"]
EXTRA = ["#1B9E9E", "#8C6BB1", "#B2742F", "#5A8F29", "#C2185B", "#3B6FB6", "#E07B91", "#6E7F80", "#9C7A00"]
CATEGORICAL = OKABE_ITO + EXTRA
BRAND = "#285780"
NAVY = "#14304A"
INK = "#1F2A36"
GRAY = "#8A96A3"
LIGHT = "#D9DEE4"
PAPER = "#F4F6F8"

BRAND_SEQ = mcolors.LinearSegmentedColormap.from_list("mvtsa_seq", ["#FFFFFF", "#CFE3F3", "#7FB2DA", BRAND, NAVY])
DIVERGING = mcolors.LinearSegmentedColormap.from_list("mvtsa_div", ["#D55E00", "#F3E6DC", "#FFFFFF", "#DCE7F2",
                                                                    "#0072B2"])
#: primitive colors of the qualitative trend representation
EPISODE_COLORS = {"A": "#0072B2", "D": "#56B4E9", "E": "#1B9E9E", "B": "#D55E00", "C": "#E69F00", "F": "#CC79A7",
                  "G": "#8A96A3"}


def color(k: int) -> str:
    return CATEGORICAL[int(k) % len(CATEGORICAL)]


def ax_or_new(ax=None, figsize=(7.0, 3.2)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
    return ax


def standardized(X):
    A = np.asarray(X, float)
    if A.ndim == 1:
        A = A[:, None]
    sd = A.std(0)
    return (A - A.mean(0)) / np.where(sd < 1e-12, 1.0, sd)

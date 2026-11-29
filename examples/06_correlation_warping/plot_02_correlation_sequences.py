"""
When the information is in the correlation structure
====================================================

The classes of this collection share the same pool of correlation
structures and differ only in their *order*; the means and variances are
the same everywhere and the noise is strong. Sample-level DTW sees mostly
noise, while CBDTW compares the latent structures directly.
"""

import matplotlib.pyplot as plt
import pandas as pd

from mvtsa import pairwise_distances, viz
from mvtsa import warping as wp
from mvtsa.datasets import make_correlation_sequences
from mvtsa.evaluation import (
    knn_accuracy,
    mean_average_precision,
    precision_recall_curve_knn,
)

C, y = make_correlation_sequences(n_classes=4, n_per_class=10, random_state=0)
viz.plot_series(C[0][:, :4], names=["x1", "x2", "x3", "x4"])

# %%
# CBDTW against sample-level measures
# -----------------------------------
# [snippet:compare]
measures = {
    "CBDTW": wp.CBDTW(n_segments=8, n_components=2).fit(C),
    "CBDTW, Grassmann": wp.CBDTW(
        n_segments=8, n_components=2, local="grassmann"
    ).fit(C),
    "DTW": "dtw",
    "DTW_I": "dtw_i",
}
rows, curves = [], {}
for name, m in measures.items():
    D = pairwise_distances(C, metric=m)
    curves[name] = precision_recall_curve_knn(D, y, r_items=9)
    rows.append(
        {
            "measure": name,
            "1-NN": knn_accuracy(D, y),
            "mAP": mean_average_precision(D, y),
        }
    )
print(pd.DataFrame(rows).round(3).to_string(index=False))
# [/snippet:compare]
viz.plot_precision_recall(curves)

# %%
# Parameter study: number of segments and of principal components
# ---------------------------------------------------------------
for k in (4, 8, 12):
    for q in (1, 2, 3):
        D = wp.CBDTW(n_segments=k, n_components=q).fit(C).pairwise()
        print(
            f"{k:2d} segments, {q} PCs: mAP {mean_average_precision(D, y):.3f}"
        )
plt.show()

"""
Clustering multivariate recordings: BasicMotions
================================================

Forty recordings of four activities (standing, walking, running, badminton)
from a wrist-worn accelerometer and gyroscope (UEA archive). Elastic
measures, correlation-based warping, interpretable features and path
signatures (Chen, 1958; Lyons, 2014) are compared as bases for clustering,
and consensus clustering combines them.
"""

import matplotlib.pyplot as plt
import pandas as pd

from mvtsa import clustering as cl
from mvtsa import pairwise_distances, viz
from mvtsa import warping as wp
from mvtsa.datasets import load_basic_motions
from mvtsa.evaluation import clustering_scores

C, y = load_basic_motions()

# %%
# Distance-based and feature-based clustering
# -------------------------------------------
# [snippet:motions]
D_dtw = pairwise_distances(C, metric="dtw_i", window=0.1)
D_cb = (
    wp.CBDTW(n_segments=6, n_components=2, local="gaussian_w2")
    .fit(C)
    .pairwise()
)
models = {
    "Ward, DTW_I": cl.HierarchicalClustering(
        4, linkage="ward", metric="precomputed"
    ).fit(D_dtw),
    "Ward, CBDTW (W2)": cl.HierarchicalClustering(
        4, linkage="ward", metric="precomputed"
    ).fit(D_cb),
    "k-medoids, CBDTW (W2)": cl.KMedoids(4, metric="precomputed").fit(D_cb),
    "spectral, CBDTW (W2)": cl.SpectralClustering(4, metric="precomputed").fit(
        D_cb
    ),
    "features + k-means": cl.FeatureClustering(features="catch").fit(C),
    "signatures + k-means": cl.FeatureClustering(
        features="signature", signature_depth=2
    ).fit(C),
}
models["consensus"] = cl.ConsensusClustering(n_clusters=4).fit_partitions(
    [m.labels_ for m in models.values()]
)
rows = [
    {"model": k, **clustering_scores(y, m.labels_)} for k, m in models.items()
]
print(pd.DataFrame(rows).round(3).to_string(index=False))
# [/snippet:motions]

# %%
# Average linkage isolates a few outlying recordings in clusters of their
# own and leaves one huge cluster (try it); Ward's criterion and the
# medoid-based methods give balanced partitions. The interpretable features
# and the Gaussian segment models carry most of the information.
viz.plot_embedding(D_cb, y, method="sammon")
plt.show()

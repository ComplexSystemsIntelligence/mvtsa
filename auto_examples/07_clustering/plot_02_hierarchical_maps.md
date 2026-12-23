> Hierarchical clustering of a distance matrix shows the structure of a collection at every level. Sammon mapping (Sammon, 1969) draws the matrix in two dimensions while preserving small distances;

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_02_hierarchical_maps.html

# Hierarchical clustering and distance maps

Hierarchical clustering of a distance matrix shows the structure of a collection at every level. Sammon mapping (Sammon, 1969) draws the matrix in two dimensions while preserving small distances; the fuzzy Sammon mapping (Feil, Balaskó and Abonyi, 2007) maps the objects relative to the cluster prototypes using the fuzzy memberships, which makes the map of a large collection fast and faithful to the clustering.

```Python
import matplotlib.pyplot as plt
import numpy as np

from mvtsa import clustering as cl
from mvtsa import [pairwise_distances](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html#mvtsa.pairwise_distances), viz
from mvtsa.datasets import [make_cbf](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_cbf.html#mvtsa.datasets.make_cbf)
from mvtsa.evaluation import [clustering_scores](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.clustering_scores.html#mvtsa.evaluation.clustering_scores)

C, y = [make_cbf](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_cbf.html#mvtsa.datasets.make_cbf)(n_per_class=20, random_state=1)
D = [pairwise_distances](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html#mvtsa.pairwise_distances)(C, metric="dtw", window=0.1)

```

## Dendrogram and ordered distance matrix

```Python
hc = [cl.HierarchicalClustering](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.HierarchicalClustering.html#mvtsa.clustering.HierarchicalClustering)(
    n_clusters=3, linkage="average", metric="precomputed"
).fit(D)
print([clustering_scores](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.clustering_scores.html#mvtsa.evaluation.clustering_scores)(y, hc.labels_))
[viz.plot_dendrogram](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_dendrogram.html#mvtsa.viz.plot_dendrogram)(hc.linkage_matrix_, labels=y, truncate=30)
[viz.plot_distance_matrix](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_distance_matrix.html#mvtsa.viz.plot_distance_matrix)(D, hc.labels_)

```

- ![plot 02 hierarchical maps](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_02_hierarchical_maps_001.png)- ![plot 02 hierarchical maps](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_02_hierarchical_maps_002.png)```
{'ari': 0.35748971958754366, 'ami': 0.4398821099950448, 'nmi': 0.4589753715390286, 'purity': 0.75, 'accuracy': 0.75}

<Axes: >

```## Sammon and fuzzy Sammon maps

```Python
fcm = [cl.FuzzyCMedoids](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.FuzzyCMedoids.html#mvtsa.clustering.FuzzyCMedoids)(3, metric="precomputed", random_state=0).fit(D)
Y_fuzzy, Z_proto = [viz.fuzzy_sammon](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.fuzzy_sammon.html#mvtsa.viz.fuzzy_sammon)(D, fcm.memberships_, fcm.medoid_indices_)
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(9, 4))
[viz.plot_embedding](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_embedding.html#mvtsa.viz.plot_embedding)(D, y, method="sammon", ax=axes[0])
for k in [np.unique](https://numpy.org/doc/stable/reference/generated/numpy.unique.html#numpy.unique)(y):
    axes[1].scatter(*Y_fuzzy[y == k].T, s=22, label=str(k))
axes[1].scatter(*Z_proto.T, marker="*", s=200, color="k", label="prototypes")
axes[1].set_title("fuzzy Sammon mapping")
axes[1].legend(frameon=False)

```

![Sammon mapping (stress 0.223), fuzzy Sammon mapping](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_02_hierarchical_maps_003.png)

```
<matplotlib.legend.Legend object at 0x7fd2bc649190>

```

## Parameter study: the linkage

Cylinder and bell differ only in which side of the plateau rises slowly, so they are hard to separate without labels: the clustering task is much harder than 1-NN classification on the same distances.

```Python
for link in ("single", "complete", "average", "ward"):
    lab = (
        [cl.HierarchicalClustering](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.HierarchicalClustering.html#mvtsa.clustering.HierarchicalClustering)(3, linkage=link, metric="precomputed")
        .fit(D)
        .labels_
    )
    print(
        f"{link:8s} ARI {[clustering_scores](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.clustering_scores.html#mvtsa.evaluation.clustering_scores)(y, lab)['ari']:.3f}  cluster sizes {[np.bincount](https://numpy.org/doc/stable/reference/generated/numpy.bincount.html#numpy.bincount)(lab).tolist()}"
    )
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

```
single   ARI 0.020  cluster sizes [4, 55, 1]
complete ARI 0.080  cluster sizes [47, 5, 8]
average  ARI 0.357  cluster sizes [11, 16, 33]
ward     ARI 0.142  cluster sizes [8, 23, 29]

```

**Total running time of the script:** (0 minutes 0.397 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)

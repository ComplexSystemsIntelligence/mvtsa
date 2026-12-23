> Agglomerative clustering on a distance matrix. SciPy linkage matrix (dendrogram). Hierarchical clustering and distance maps Clustering multivariate recordings: BasicMotions

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.HierarchicalClustering.html

# mvtsa.clustering.HierarchicalClustering

classmvtsa.clustering.HierarchicalClustering(*n_clusters=3*, *distance_threshold=None*, *linkage='average'*, *metric='dtw'*, *metric_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/distance_based.html#HierarchicalClustering)

Bases: `_ClusterMixin`

Agglomerative clustering on a distance matrix.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

**distance_threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

**linkage**{“average”, “complete”, “single”, “weighted”, “ward”}

**metric**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`callable()`](https://docs.python.org/3/builtins/functions.html#callable), [`object`](https://docs.python.org/3/builtins/functions.html#object)`with``pairwise` or `"precomputed"`

Attributes:

**linkage_matrix_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

SciPy linkage matrix (dendrogram).

**labels_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

## Examples using `mvtsa.clustering.HierarchicalClustering`

!

[Hierarchical clustering and distance maps](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_02_hierarchical_maps.html)

Hierarchical clustering and distance maps

!

[Clustering multivariate recordings: BasicMotions](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_03_basic_motions.html)

Clustering multivariate recordings: BasicMotions

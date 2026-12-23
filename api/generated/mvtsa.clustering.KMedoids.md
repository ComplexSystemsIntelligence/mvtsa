> k-medoids by PAM (BUILD + SWAP) on a distance matrix. Partitional clustering: k-means, k-Shape, k-medoids Clustering multivariate recordings: BasicMotions

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.KMedoids.html

# mvtsa.clustering.KMedoids

classmvtsa.clustering.KMedoids(*n_clusters=3*, *metric='dtw'*, *max_iter=100*, *metric_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/partitional.html#KMedoids)

Bases: `_ClusterMixin`

k-medoids by PAM (BUILD + SWAP) on a distance matrix.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**metric**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`callable()`](https://docs.python.org/3/builtins/functions.html#callable), [`object`](https://docs.python.org/3/builtins/functions.html#object)`with``pairwise` or `"precomputed"`

**max_iter**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**metric_params**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `optional`

Attributes:

**medoid_indices_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

**labels_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

**inertia_**[`float`](https://docs.python.org/3/builtins/functions.html#float)

## Examples using `mvtsa.clustering.KMedoids`

!

[Partitional clustering: k-means, k-Shape, k-medoids](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_01_partitional.html)

Partitional clustering: k-means, k-Shape, k-medoids

!

[Clustering multivariate recordings: BasicMotions](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_03_basic_motions.html)

Clustering multivariate recordings: BasicMotions

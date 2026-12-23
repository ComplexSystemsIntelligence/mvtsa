> Assignment distance; the centroid is the mean, the DBA average or the soft-DTW barycenter, respectively. Partitional clustering: k-means, k-Shape, k-medoids

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.TimeSeriesKMeans.html

# mvtsa.clustering.TimeSeriesKMeans

classmvtsa.clustering.TimeSeriesKMeans(*n_clusters=3*, *metric='euclidean'*, *max_iter=20*, *n_init=2*, *window=None*, *gamma=1.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/partitional.html#TimeSeriesKMeans)

Bases: `_ClusterMixin`

k-means for time series.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**metric**{“euclidean”, “dtw”, “soft_dtw”}

Assignment distance; the centroid is the mean, the DBA average or the soft-DTW barycenter, respectively.

**max_iter, n_init**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**window**`DTW``window` (`metric` “dtw”).

**gamma**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Soft-DTW smoothing.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Attributes:

**cluster_centers_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``arrays`

**labels_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

**inertia_**[`float`](https://docs.python.org/3/builtins/functions.html#float)

## Examples using `mvtsa.clustering.TimeSeriesKMeans`

!

[Partitional clustering: k-means, k-Shape, k-medoids](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_01_partitional.html)

Partitional clustering: k-means, k-Shape, k-medoids

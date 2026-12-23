> DBSCAN or HDBSCAN on a time series distance matrix (label -1 = noise). DBSCAN radius (default: the 10 % quantile of the distances).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.DensityClustering.html

# mvtsa.clustering.DensityClustering

classmvtsa.clustering.DensityClustering(*method='hdbscan'*, *eps=None*, *min_samples=3*, *metric='dtw'*, *metric_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/distance_based.html#DensityClustering)

Bases: `_ClusterMixin`

DBSCAN or HDBSCAN on a time series distance matrix (label -1 = noise).

Parameters:

**method**{“hdbscan”, “dbscan”}

**eps**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

DBSCAN radius (default: the 10 % quantile of the distances).

**min_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int)

> Clustering of objects moving in a common phase space. "neighborhood": DBSCAN on 1- the neighbourhood-preservation similarity (objects that stay neighbours over the observation period);

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.TrajectoryClustering.html

# mvtsa.clustering.TrajectoryClustering

classmvtsa.clustering.TrajectoryClustering(*method='neighborhood'*, *k=5*, *eps=None*, *min_samples=3*, *window=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/feature_based.html#TrajectoryClustering)

Bases: `_ClusterMixin`

Clustering of objects moving in a common phase space.

Parameters:

**method**{“neighborhood”, “trajectory”}

`"neighborhood"`: DBSCAN on $1-$ the neighbourhood-preservation similarity (objects that stay neighbours over the observation period); `"trajectory"`: DBSCAN on the mean Euclidean distance of the trajectories (objects with similar movement patterns).

**k**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Neighbourhood size.

**eps**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

DBSCAN radius (default: 0.5 for `"neighborhood"`, i.e. neighbours in at least half of the time steps; the 20 % quantile of the dissimilarities for `"trajectory"`).

**min_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

If given, the analysis is repeated in consecutive windows of this many time steps and `labels_window_` holds the labels per window (the temporal evolution of the clusters).

## Examples using `mvtsa.clustering.TrajectoryClustering`

!

[Objects that move together: trajectory clustering](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_05_trajectories.html)

Objects that move together: trajectory clustering

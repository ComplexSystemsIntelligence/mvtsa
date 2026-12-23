> Relational fuzzy c-medoids (Krishnapuram, Joshi, Nasraoui and Yi, 2001). Memberships u_ikpropto d(x_k,m_i)^-1/(m-1) with medoids m_i updated to minimize Σ_k u_ik^m d(x_k,x_j).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.FuzzyCMedoids.html

# mvtsa.clustering.FuzzyCMedoids

classmvtsa.clustering.FuzzyCMedoids(*n_clusters=3*, *m=2.0*, *metric='dtw'*, *max_iter=100*, *metric_params=None*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/partitional.html#FuzzyCMedoids)

Bases: `_ClusterMixin`

Relational fuzzy c-medoids (Krishnapuram, Joshi, Nasraoui and Yi, 2001).

Memberships $u_{ik}\propto d(x_k,m_i)^{-1/(m-1)}$ with medoids $m_i$ updated to minimize $\sum_k u_{ik}^m d(x_k,x_j)$.

Attributes:

**memberships_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`N`, `c`)

**medoid_indices_, labels_**`arrays`

## Examples using `mvtsa.clustering.FuzzyCMedoids`

!

[Partitional clustering: k-means, k-Shape, k-medoids](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_01_partitional.html)

Partitional clustering: k-means, k-Shape, k-medoids

!

[Hierarchical clustering and distance maps](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_02_hierarchical_maps.html)

Hierarchical clustering and distance maps

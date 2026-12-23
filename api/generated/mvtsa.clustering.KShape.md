> k-Shape clustering (Paparrizos and Gravano, 2015). Series are z-normalized and resampled to a common length; the distance is the shape-based distance (SBD);

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.KShape.html

# mvtsa.clustering.KShape

classmvtsa.clustering.KShape(*n_clusters=3*, *max_iter=30*, *n_init=2*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/partitional.html#KShape)

Bases: `_ClusterMixin`

k-Shape clustering (Paparrizos and Gravano, 2015).

Series are z-normalized and resampled to a common length; the distance is the shape-based distance (SBD); centroids are extracted as the leading eigenvector of $Q^{\mathsf T}S^{\mathsf T}SQ$ of the members aligned to the current centroid (per channel for multivariate data, with the shift shared by the channels).

## Examples using `mvtsa.clustering.KShape`

!

[Partitional clustering: k-means, k-Shape, k-medoids](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_01_partitional.html)

Partitional clustering: k-means, k-Shape, k-medoids

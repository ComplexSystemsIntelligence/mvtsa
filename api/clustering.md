> Clustering of time series, segments and trajectories. Partitional, hierarchical, spectral, density-based, consensus, feature-based, segment and trajectory clustering.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/clustering.html

# Clustering

Clustering of time series, segments and trajectories.

Partitional, hierarchical, spectral, density-based, consensus, feature-based, segment and trajectory clustering.

## Classes

| [`TimeSeriesKMeans`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.TimeSeriesKMeans.html#mvtsa.clustering.TimeSeriesKMeans)([n_clusters, metric, ...]) | k-means for time series. |
|---|---|
| [`KShape`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.KShape.html#mvtsa.clustering.KShape)([n_clusters, max_iter, n_init, ...]) | k-Shape clustering (Paparrizos and Gravano, 2015). |
| [`KMedoids`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.KMedoids.html#mvtsa.clustering.KMedoids)([n_clusters, metric, max_iter, ...]) | k-medoids by PAM (BUILD + SWAP) on a distance matrix. |
| [`FuzzyCMedoids`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.FuzzyCMedoids.html#mvtsa.clustering.FuzzyCMedoids)([n_clusters, m, metric, ...]) | Relational fuzzy c-medoids (Krishnapuram, Joshi, Nasraoui and Yi, 2001). |
| [`HierarchicalClustering`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.HierarchicalClustering.html#mvtsa.clustering.HierarchicalClustering)([n_clusters, ...]) | Agglomerative clustering on a distance matrix. |
| [`SpectralClustering`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.SpectralClustering.html#mvtsa.clustering.SpectralClustering)([n_clusters, metric, ...]) | Spectral clustering of time series. |
| [`DensityClustering`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.DensityClustering.html#mvtsa.clustering.DensityClustering)([method, eps, ...]) | DBSCAN or HDBSCAN on a time series distance matrix (label -1 = noise). |
| [`ConsensusClustering`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.ConsensusClustering.html#mvtsa.clustering.ConsensusClustering)([clusterers, ...]) | Evidence-accumulation consensus of several clusterings. |
| [`FeatureClustering`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.FeatureClustering.html#mvtsa.clustering.FeatureClustering)([clusterer, features, ...]) | Cluster series by feature vectors. |
| [`SegmentClustering`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.SegmentClustering.html#mvtsa.clustering.SegmentClustering)([segmenter, n_clusters, ...]) | Cluster the segments of a collection into recurring regimes. |
| [`TrajectoryClustering`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.TrajectoryClustering.html#mvtsa.clustering.TrajectoryClustering)([method, k, eps, ...]) | Clustering of objects moving in a common phase space. |

## Functions

| [`coassociation_matrix`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.coassociation_matrix.html#mvtsa.clustering.coassociation_matrix)(partitions) | Fraction of partitions in which two objects share a cluster (noise labels -1 never co-occur). |
|---|---|
| [`neighborhood_preservation`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.neighborhood_preservation.html#mvtsa.clustering.neighborhood_preservation)(trajectories[, k]) | Mean Jaccard similarity of the k-nearest-neighbour sets of every pair of objects along time. |

> Spectral clustering of time series. with the median heuristic for σ) or "gak" (the global alignment kernel is used directly as affinity). Clustering multivariate recordings: BasicMotions

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.SpectralClustering.html

# mvtsa.clustering.SpectralClustering

classmvtsa.clustering.SpectralClustering(*n_clusters=3*, *metric='dtw'*, *metric_params=None*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/distance_based.html#SpectralClustering)

Bases: `_ClusterMixin`

Spectral clustering of time series.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**metric**`distance` (`an``affinity`$\exp(-d^2/(2\sigma^2))$`is``built`

with the median heuristic for $\sigma$) or `"gak"` (the global alignment kernel is used directly as affinity).

## Examples using `mvtsa.clustering.SpectralClustering`

!

[Clustering multivariate recordings: BasicMotions](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_03_basic_motions.html)

Clustering multivariate recordings: BasicMotions

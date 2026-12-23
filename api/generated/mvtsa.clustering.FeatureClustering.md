> Cluster series by feature vectors. Clustering multivariate recordings: BasicMotions

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.FeatureClustering.html

# mvtsa.clustering.FeatureClustering

classmvtsa.clustering.FeatureClustering(*clusterer=None*, *features='catch'*, *signature_depth=2*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/feature_based.html#FeatureClustering)

Bases: `_ClusterMixin`

Cluster series by feature vectors.

Parameters:

**clusterer**scikit-learn `clusterer`, `optional` (`default``KMeans`(3))

**features**{“catch”, “signature”} `or`[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)`f(x)->vector`

**signature_depth**[`int`](https://docs.python.org/3/builtins/functions.html#int)

## Examples using `mvtsa.clustering.FeatureClustering`

!

[Clustering multivariate recordings: BasicMotions](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_03_basic_motions.html)

Clustering multivariate recordings: BasicMotions

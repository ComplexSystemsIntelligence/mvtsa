> Cluster the segments of a collection into recurring regimes. and segment_distance_matrix() Regime of every segment (aligned with segment_index_). Clustering segments: recurring patterns across series

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.clustering.SegmentClustering.html

# mvtsa.clustering.SegmentClustering

classmvtsa.clustering.SegmentClustering(*segmenter=None*, *n_clusters=3*, *descriptor='gaussian'*, *metric='gaussian_w2'*, *linkage='average'*, *n_components=2*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/clustering/feature_based.html#SegmentClustering)

Bases: `_ClusterMixin`

Cluster the segments of a collection into recurring regimes.

Parameters:

**segmenter**`segmenter`[`object`](https://docs.python.org/3/builtins/functions.html#object) (`applied``to``every``series`)

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**descriptor, metric**`see`[`segment_descriptors()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.segment_descriptors.html#mvtsa.segmentation.segment_descriptors)

and [`segment_distance_matrix()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.segment_distance_matrix.html#mvtsa.segmentation.segment_distance_matrix)

**linkage**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Attributes:

**segmentations_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Segmentation` (`with``state``labels`)

**segment_index_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of` (`series`, `segment`) `pairs`, `one``per``clustered``segment`

**labels_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

Regime of every segment (aligned with `segment_index_`).

## Examples using `mvtsa.clustering.SegmentClustering`

!

[Clustering segments: recurring patterns across series](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_04_segment_clustering.html)

Clustering segments: recurring patterns across series

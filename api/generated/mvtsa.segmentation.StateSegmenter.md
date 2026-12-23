> Segment-then-cluster state detection. Any segmenter of the package (default: bottom-up with the Gaussian cost and n_segments=20). Number of states; alternatively distance_threshold.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.StateSegmenter.html

# mvtsa.segmentation.StateSegmenter

classmvtsa.segmentation.StateSegmenter(*segmenter=None*, *n_states=3*, *descriptor='gaussian'*, *metric='gaussian_w2'*, *linkage='average'*, *distance_threshold=None*, *merge_adjacent=True*, *n_components=2*, *min_length=0.5*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/states.html#StateSegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Segment-then-cluster state detection.

Parameters:

**segmenter**`segmenter`[`object`](https://docs.python.org/3/builtins/functions.html#object)

Any segmenter of the package (default: bottom-up with the Gaussian cost and `n_segments=20`).

**n_states**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Number of states; alternatively `distance_threshold`.

**descriptor**{“gaussian”, “pca”, “mean”}

**metric**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

See [`segment_distance_matrix()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.segment_distance_matrix.html#mvtsa.segmentation.segment_distance_matrix).

**linkage**{“average”, “complete”, “single”, “ward”}

Agglomerative clustering of the segment models (Ward only with the Euclidean metric on means).

**distance_threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

**merge_adjacent**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Merge consecutive segments that received the same state.

**min_length**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Segments shorter than this (default: half the mean segment length) do not take part in the clustering – they are typically transitions – and receive the state of the nearest cluster afterwards. A float is a fraction of the mean segment length.

Attributes:

**base_segmentation_**`Segmentation`

**distance_matrix_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

**linkage_matrix_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

SciPy linkage of the segment models (for dendrograms).

## Examples using `mvtsa.segmentation.StateSegmenter`

!

[Recurring operating states](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_02_states.html)

Recurring operating states

!

[A one-page segmentation report](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_01_dashboard.html)

A one-page segmentation report

!

[Grade transitions of a polymerization reactor](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_01_polymer_grades.html)

Grade transitions of a polymerization reactor

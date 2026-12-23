> Ensemble segmentation by boundary agreement. Members of the ensemble (any objects with segment(X)). Kernel bandwidth in samples ("auto": 1 % of the series length, at least 3).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.ConsensusSegmenter.html

# mvtsa.segmentation.ConsensusSegmenter

classmvtsa.segmentation.ConsensusSegmenter(*segmenters*, *bandwidth='auto'*, *threshold=0.5*, *n_segments=None*, *weights=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/consensus.html#ConsensusSegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Ensemble segmentation by boundary agreement.

Parameters:

**segmenters**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``segmenters`

Members of the ensemble (any objects with `segment(X)`).

**bandwidth**[`float`](https://docs.python.org/3/builtins/functions.html#float) or “auto”

Kernel bandwidth in samples (`"auto"`: 1 % of the series length, at least 3).

**threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Minimal agreement of a consensus change point (0.5 = majority).

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Keep the `n_segments-1` highest peaks instead of thresholding.

**weights**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `optional`

Member weights.

Attributes:

**agreement_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

**members_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Segmentation`

## Examples using `mvtsa.segmentation.ConsensusSegmenter`

!

[Consensus of segmentations](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_05_consensus.html)

Consensus of segmentations

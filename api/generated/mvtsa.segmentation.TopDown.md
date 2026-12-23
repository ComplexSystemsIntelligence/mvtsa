> Binary segmentation: repeatedly split the segment whose best split reduces the total cost most. Candidate split points every jump samples. Costs and search strategies

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.TopDown.html

# mvtsa.segmentation.TopDown

classmvtsa.segmentation.TopDown(*cost='l2'*, *n_segments=None*, *penalty=None*, *min_size=None*, *jump=1*, *cost_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#TopDown)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Binary segmentation: repeatedly split the segment whose best split reduces the total cost most.

Parameters:

**cost, n_segments, penalty, min_size, cost_params**

As in [`BottomUp`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BottomUp.html#mvtsa.segmentation.BottomUp).

**jump**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Candidate split points every `jump` samples.

## Examples using `mvtsa.segmentation.TopDown`

!

[Costs and search strategies](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_01_costs_and_search.html)

Costs and search strategies

!

[Consensus of segmentations](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_05_consensus.html)

Consensus of segmentations

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

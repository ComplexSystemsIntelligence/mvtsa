> Exact minimization of the total cost for a fixed number of segments by dynamic programming over a grid of candidate change points. Complexity O(c,M^2) cost evaluations with M = T/jump.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.OptimalPartition.html

# mvtsa.segmentation.OptimalPartition

classmvtsa.segmentation.OptimalPartition(*cost='l2'*, *n_segments=2*, *min_size=None*, *jump=5*, *cost_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#OptimalPartition)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Exact minimization of the total cost for a fixed number of segments by dynamic programming over a grid of candidate change points.

Complexity $O(c\,M^2)$ cost evaluations with $M = T/\text{jump}$.

## Examples using `mvtsa.segmentation.OptimalPartition`

!

[Costs and search strategies](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_01_costs_and_search.html)

Costs and search strategies

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

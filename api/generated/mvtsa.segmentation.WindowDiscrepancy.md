> Sliding two-window discrepancy d(t)=cost(t-w,t+w)-cost(t-w,t)-cost(t,t+w) and peak picking (Truong, Oudre and Vayatis, 2020). Half-width w of the window.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.WindowDiscrepancy.html

# mvtsa.segmentation.WindowDiscrepancy

classmvtsa.segmentation.WindowDiscrepancy(*cost='l2'*, *width=50*, *n_segments=None*, *penalty=None*, *cost_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#WindowDiscrepancy)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Sliding two-window discrepancy $d(t)=cost(t-w,t+w)-cost(t-w,t)-cost(t,t+w)$ and peak picking (Truong, Oudre and Vayatis, 2020).

Parameters:

**width**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Half-width `w` of the window.

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Keep the `n_segments-1` highest peaks; otherwise peaks above `penalty` are kept.

## Examples using `mvtsa.segmentation.WindowDiscrepancy`

!

[Costs and search strategies](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_01_costs_and_search.html)

Costs and search strategies

!

[Consensus of segmentations](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_05_consensus.html)

Consensus of segmentations

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

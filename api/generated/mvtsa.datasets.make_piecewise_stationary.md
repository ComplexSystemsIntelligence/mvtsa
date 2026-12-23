> Piecewise stationary Gaussian series. What differs between the states. Number of distinct states (segments cycle through them); default: one state per segment.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_piecewise_stationary.html

# mvtsa.datasets.make_piecewise_stationary

mvtsa.datasets.make_piecewise_stationary(*n_segments=4*, *length=200*, *n_variables=3*, *change='mean'*, *n_states=None*, *noise=1.0*, *vary=0.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/datasets/generators.html#make_piecewise_stationary)

Piecewise stationary Gaussian series.

Parameters:

**change**{“mean”, “variance”, “correlation”, “all”}

What differs between the states.

**n_states**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Number of distinct states (segments cycle through them); default: one state per segment.

**vary**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Relative variation of the segment lengths (0 = equal lengths).

Returns:

**X**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`T`, `n`)

**change_points**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

**states**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (n_segments,)

## Examples using `mvtsa.datasets.make_piecewise_stationary`

!

[Costs and search strategies](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_01_costs_and_search.html)

Costs and search strategies

!

[How many segments?](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_03_number_of_segments.html)

How many segments?

!

[Bayesian on-line change point detection](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_01_bocpd.html)

Bayesian on-line change point detection

!

[Predictive homogeneity with any scikit-learn model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_04_predictive.html)

Predictive homogeneity with any scikit-learn model

!

[Consensus of segmentations](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_05_consensus.html)

Consensus of segmentations

!

[Segmentation of a data stream](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_06_streaming.html)

Segmentation of a data stream

!

[Is the segmentation stable?](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_02_stability.html)

Is the segmentation stable?

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

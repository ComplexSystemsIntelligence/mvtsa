> Bayesian on-line change point detection. Expected run length λ (samples between changes). Normal–inverse-Wishart (full covariance) or independent Normal–Gamma models.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BOCPD.html

# mvtsa.segmentation.BOCPD

classmvtsa.segmentation.BOCPD(*hazard=200.0*, *model='full'*, *prior_kappa=0.1*, *prior_nu=None*, *prior_scale=1.0*, *max_run=500*, *delay=5*, *threshold=0.5*, *min_distance=10*, *standardize=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/bayesian.html#BOCPD)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Bayesian on-line change point detection.

Parameters:

**hazard**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Expected run length $\lambda$ (samples between changes).

**model**{“full”, “diag”}

Normal–inverse-Wishart (full covariance) or independent Normal–Gamma models.

**prior_kappa, prior_nu**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Prior pseudo-counts of the mean and the covariance.

**prior_scale**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Prior covariance scale relative to the within-segment noise variance (estimated from the median absolute first difference).

**max_run**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Truncation of the run-length distribution.

**delay**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Delay of the change evidence (see module documentation).

**threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Peaks of the change probability above the threshold are change points.

**min_distance**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Minimal distance of change points.

**standardize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Attributes:

**run_length_posterior_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`T`, `max_run` + 1)

**change_probability_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

**map_run_length_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

## Examples using `mvtsa.segmentation.BOCPD`

!

[Bayesian on-line change point detection](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_01_bocpd.html)

Bayesian on-line change point detection

!

[Consensus of segmentations](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_05_consensus.html)

Consensus of segmentations

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

!

[Tuning segmenter parameters](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_04_tuning.html)

Tuning segmenter parameters

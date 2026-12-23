> Segmentation of historical data by the information they carry on the parameters of a process model. fit takes the sensitivities S (T, p) or (T, n_outputs, p) (computed from the model along the measured inputs, e.g.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.FisherSegmenter.html

# mvtsa.segmentation.FisherSegmenter

classmvtsa.segmentation.FisherSegmenter(*method='criterion'*, *n_segments=3*, *criterion='E'*, *window=30*, *segmentation='bottomup'*, *n_eigenvectors=1*, *initial_size=10*, *Q=None*, *log_criterion=True*, *threshold=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/fisher.html#FisherSegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Segmentation of historical data by the information they carry on the parameters of a process model.

`fit` takes the *sensitivities*`S``(T,p)` or `(T,n_outputs,p)` (computed from the model along the measured inputs, e.g. by [`finite_difference_sensitivities()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.finite_difference_sensitivities.html#mvtsa.segmentation.finite_difference_sensitivities) or [`arx_sensitivities()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.arx_sensitivities.html#mvtsa.segmentation.arx_sensitivities)), not the raw measurements.

Parameters:

**method**{“criterion”, “eigen”}

See the module documentation.

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

**criterion**{“E”, “logD”, “A”, “Emin”}

OED criterion of the `"criterion"` method.

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Moving window of the criterion series.

**segmentation**{“bottomup”, “paa”}

How the criterion series is segmented: bottom-up with the L2 cost, or PAA (equal-length frames) as in Dobos et al. (2009).

**n_eigenvectors**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of leading FIM eigenvectors compared by the `"eigen"` method.

**initial_size**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Initial segment length of the bottom-up searches.

**Q**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `optional`

Output weighting (inverse measurement-error covariance).

**log_criterion**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Segment the logarithm of a positive criterion (E, A, Emin).

Attributes:

**criterion_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

Evaluating time series (`"criterion"` method).

**ranking_**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

OED criteria of every segment, most informative first (by logD).

Examples

```
>>> rng = np.random.default_rng(1)
>>> u = np.r_[np.zeros(100), rng.normal(size=100), np.zeros(100)]
>>> S = np.column_stack([u, 0.1 * np.ones(300)])     # sensitivities
>>> seg = FisherSegmenter(n_segments=3, window=20).segment(S)
>>> seg.n_segments
3

```

rank_segments(*segmentation=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/fisher.html#FisherSegmenter.rank_segments)

OED criteria of every segment, most informative (largest logD) first.

## Examples using `mvtsa.segmentation.FisherSegmenter`

!

[Informative segments for parameter estimation (MMA polymerization)](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_05_fisher_mma.html)

Informative segments for parameter estimation (MMA polymerization)

!

[Grade transitions of a polymerization reactor](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_01_polymer_grades.html)

Grade transitions of a polymerization reactor

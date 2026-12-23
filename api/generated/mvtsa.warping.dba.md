> DTW barycenter averaging of a (multivariate) collection. Initial average (default: the medoid). Length of the average (resampled initial average). Weights of the series (weighted DBA).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.dba.html

# mvtsa.warping.dba

mvtsa.warping.dba(*collection*, *n_iter=15*, *init=None*, *length=None*, *window=None*, *weights=None*, *tol=1e-06*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/averaging.html#dba)

DTW barycenter averaging of a (multivariate) collection.

Parameters:

**init**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `optional`

Initial average (default: the medoid).

**length**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Length of the average (resampled initial average).

**window**`DTW` window.

**weights**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `optional`

Weights of the series (weighted DBA).

## Examples using `mvtsa.warping.dba`

!

[Soft-DTW: a differentiable alignment and its uncertainty](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_03_soft_dtw.html)

Soft-DTW: a differentiable alignment and its uncertainty

!

[Looking inside alignments and collections](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_04_warping_maps.html)

Looking inside alignments and collections

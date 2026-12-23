> Bottom-up segmentation by predictive homogeneity. Stop merging when the smallest dissimilarity exceeds it. Further arguments of ClassifierHomogeneity or RegressionHomogeneity.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.PredictiveSegmenter.html

# mvtsa.segmentation.PredictiveSegmenter

classmvtsa.segmentation.PredictiveSegmenter(*kind='classifier'*, *estimator=None*, *n_segments=None*, *threshold=None*, *initial_size=30*, *criterion_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/predictive.html#PredictiveSegmenter)

Bases: [`NeighborMergeSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.NeighborMergeSegmenter.html#mvtsa.segmentation.NeighborMergeSegmenter)

Bottom-up segmentation by predictive homogeneity.

Parameters:

**kind**{“classifier”, “regression”}

**estimator**scikit-learn `estimator`, `optional`

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

**threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Stop merging when the smallest dissimilarity exceeds it.

**initial_size**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**criterion_params**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `optional`

Further arguments of [`ClassifierHomogeneity`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.ClassifierHomogeneity.html#mvtsa.segmentation.ClassifierHomogeneity) or [`RegressionHomogeneity`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.RegressionHomogeneity.html#mvtsa.segmentation.RegressionHomogeneity).

Examples

```
>>> from mvtsa.datasets import make_piecewise_stationary
>>> X, cps, _ = make_piecewise_stationary(3, 120, 2, random_state=0)
>>> PredictiveSegmenter(n_segments=3, initial_size=40).segment(X).change_points.tolist()
[120, 240]

```

## Examples using `mvtsa.segmentation.PredictiveSegmenter`

!

[Predictive homogeneity with any scikit-learn model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_04_predictive.html)

Predictive homogeneity with any scikit-learn model

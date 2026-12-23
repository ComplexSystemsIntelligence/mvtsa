> Segmentation by the homogeneity of local PCA models. Number of segments (see mvtsa.segmentation.selection for choosing it from the cost curve). Retained principal components;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.PCASegmenter.html

# mvtsa.segmentation.PCASegmenter

classmvtsa.segmentation.PCASegmenter(*n_segments=2*, *n_components=0.95*, *statistic='Q'*, *search='bottomup'*, *initial_size=10*, *aggregate='sum'*, *scale=True*, *lags=0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/latent.html#PCASegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Segmentation by the homogeneity of local PCA models.

Parameters:

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of segments (see `mvtsa.segmentation.selection` for choosing it from the cost curve).

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float) or [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Retained principal components; a float is a fraction of variance (90–95 % is common practice, Bankó 2015).

**statistic**{“Q”, “T2”, “both”}

`"Q"` segments by the change of the correlation structure, `"T2"` by the drift of the operating point inside the principal subspace.

**search**{“bottomup”, “topdown”, “optimal”}

**initial_size**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Initial segment length of the bottom-up search; for dynamic PCA at least five samples per lagged variable are used.

**aggregate**{“sum”, “mean”}

See [`CostPCA`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.CostPCA.html#mvtsa.segmentation.CostPCA).

**scale**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Standardize the variables first.

**lags**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Lags of dynamic PCA (0: static PCA).

Attributes:

**segmentation_**`Segmentation`

**tree_**[`MergeTree`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.MergeTree.html#mvtsa.segmentation.MergeTree) (bottom-up `search``only`)

**models_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``PCAModel`

The local PCA model of every segment.

Examples

```
>>> from mvtsa.datasets import make_correlation_switching
>>> X, cps, _ = make_correlation_switching(n_segments=3, length=200, random_state=0)
>>> PCASegmenter(n_segments=3, n_components=1).segment(X).change_points.tolist()
[200, 400]

```

## Examples using `mvtsa.segmentation.PCASegmenter`

!

[PCA segmentation with the T² and Q statistics](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_01_pca_t2_q.html)

PCA segmentation with the T² and Q statistics

!

[Dynamic PCA segmentation](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_02_dynamic_pca.html)

Dynamic PCA segmentation

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

!

[Tuning segmenter parameters](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_04_tuning.html)

Tuning segmenter parameters

!

[Experiment tracking and model cards](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_03_tracking_cards.html)

Experiment tracking and model cards

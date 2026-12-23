> On-line segmentation with recursive (dynamic) PCA. A recursive PCA model with a variable forgetting factor is updated at every sample (RecursivePCA). The model of the current segment is frozen after warmup samples;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.RecursivePCASegmenter.html

# mvtsa.segmentation.RecursivePCASegmenter

classmvtsa.segmentation.RecursivePCASegmenter(*threshold=0.8*, *n_components=2*, *forgetting=0.98*, *variable_forgetting=True*, *lags=0*, *warmup=50*, *patience=5*, *scale=True*, *refine=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/latent.html#RecursivePCASegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

On-line segmentation with recursive (dynamic) PCA.

A recursive PCA model with a variable forgetting factor is updated at every sample ([`RecursivePCA`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.RecursivePCA.html#mvtsa.representation.RecursivePCA)). The model of the current segment is frozen after `warmup` samples; when the Krzanowski similarity between the running model and the segment model stays below `threshold` for `patience` consecutive samples, a change point is declared at the first of them and a new segment starts (Dobos and Abonyi, 2012). The detector works sample by sample, so it can be run on a stream with [`partial_fit()`].

Parameters:

**threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Similarity limit in [0, 1].

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Components compared.

**forgetting**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Nominal forgetting factor of the recursive model.

**variable_forgetting**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Use the Fortescue-type variable forgetting factor.

**lags**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Dynamic PCA lags.

**warmup**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Samples used to build the model of a new segment.

**patience**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Consecutive low-similarity samples required for a change.

**scale**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)`or` (`mean`, `std`)

Standardization; `True` uses the statistics of the series passed to `fit()`, a tuple fixes them for streaming use.

**refine**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

After a detection, localize the change retrospectively: the split of the samples of the current segment that minimizes the two-segment PCA $Q$ + $T^2$ (Gaussian) cost; the detection delay of the recursive model is removed from the reported change point.

Attributes:

**similarity_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

Similarity profile (NaN during warm-up).

**forgetting_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

Forgetting factor used at every sample.

partial_fit(*x*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/latent.html#RecursivePCASegmenter.partial_fit)

Process one sample; returns `True` if a change point was declared.

## Examples using `mvtsa.segmentation.RecursivePCASegmenter`

!

[On-line segmentation with recursive PCA](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_03_recursive_pca.html)

On-line segmentation with recursive PCA

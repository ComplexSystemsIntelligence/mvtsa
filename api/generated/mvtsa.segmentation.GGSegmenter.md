> Fuzzy segmentation with time-constrained PPCA clusters. Initial number of clusters (segments). Latent dimension of the PPCA models. Fuzzy exponent (m=2 makes the memberships equal to the EM posterior probabilities of the mixture).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.GGSegmenter.html

# mvtsa.segmentation.GGSegmenter

classmvtsa.segmentation.GGSegmenter(*n_segments=4*, *n_components=1*, *m=2.0*, *max_iter=100*, *tol=1e-05*, *merge=True*, *merge_threshold=0.85*, *lags=0*, *scale=True*, *min_sigma_t=0.005*, *min_weight=0.02*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/fuzzy.html#GGSegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Fuzzy segmentation with time-constrained PPCA clusters.

Parameters:

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Initial number of clusters (segments).

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Latent dimension of the PPCA models.

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Fuzzy exponent ($m=2$ makes the memberships equal to the EM posterior probabilities of the mixture).

**max_iter, tol**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float)

Iteration control.

**merge**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Apply compatible cluster merging after convergence.

**merge_threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Minimal compatibility of two adjacent clusters for merging: the Krzanowski similarity of their PPCA subspaces times $\exp(-\tfrac12\Delta^2)$, where $\Delta$ is the distance of their means in units of the average model standard deviation.

**min_weight**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Clusters whose total membership is below this fraction of the series length are removed before merging.

**lags**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Dynamic extension (lag-extended PPCA models).

**scale**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Standardize the variables first.

**min_sigma_t**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Lower bound of the time spread of a cluster, as a fraction of the series length.

Attributes:

**memberships_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`T`, `c`)

Fuzzy memberships, clusters ordered in time.

**centers_t_, sigmas_t_**`arrays` (c,)

Time centers and spreads of the segments.

**models_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``PPCAModel`

**n_iter_**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Examples

```
>>> from mvtsa.datasets import make_correlation_switching
>>> X, cps, _ = make_correlation_switching(n_segments=3, length=150, random_state=2)
>>> seg = GGSegmenter(n_segments=3, n_components=1, merge=False).segment(X)
>>> seg.memberships.shape
(450, 3)

```

## Examples using `mvtsa.segmentation.GGSegmenter`

!

[Fuzzy segmentation with the modified Gath–Geva algorithm](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_04_fuzzy_segmentation.html)

Fuzzy segmentation with the modified Gath--Geva algorithm

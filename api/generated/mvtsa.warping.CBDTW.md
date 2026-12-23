> Correlation-based dynamic time warping (Bankó and Abonyi, 2012). Steps (Bankó, 2015, Section 3.1): (1) every series of the database is segmented by the homogeneity of its correlation structure – bottom-up with the PCA Q (or T^2)…

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html

# mvtsa.warping.CBDTW

classmvtsa.warping.CBDTW(*n_segments=10*, *n_components=2*, *statistic='Q'*, *lags=0*, *local='krzanowski'*, *window=None*, *step='symmetric1'*, *warping=True*, *standardize=True*, *initial_size=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/segment_dtw.html#CBDTW)

Bases: `_SegmentedCollection`

Correlation-based dynamic time warping (Bankó and Abonyi, 2012).

Steps (Bankó, 2015, Section 3.1): (1) every series of the database is segmented by the homogeneity of its correlation structure – bottom-up with the PCA $Q$ (or $T^2$) cost; (2) a query is segmented in the same way; (3) DTW aligns the segment sequences with the local dissimilarity $1-s_{PCA}$.

Parameters:

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [`float`](https://docs.python.org/3/builtins/functions.html#float)

Segments per series; a float in (0, 1) is a fraction of the length.

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Principal components of the segment models (and of the segmentation cost).

**statistic**{“Q”, “T2”}

Segmentation cost.

**lags**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Dynamic PCA lags: `lags>0` gives the process-dynamics-aware measure of thesis II.

**local**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str) or [`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

Local dissimilarity of the segment models: `"krzanowski"` (CBDTW), `"lambda"`, `"eros"`, `"grassmann"`, `"chordal"` or the Riemannian `"log_euclidean"`, `"affine_invariant"`, `"bures_wasserstein"`, `"gaussian_w2"`, `"jeffreys"`, or a [`MixedSegmentDistance`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.MixedSegmentDistance.html#mvtsa.warping.MixedSegmentDistance).

**window**`DTW``window``over``segment``indices` (`see`[`window_mask()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.window_mask.html#mvtsa.warping.window_mask)).

**step**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Step pattern (Bankó used type I = `"symmetric1"`).

**warping**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

`False` gives SEGPCA (rigid segment-wise comparison).

**standardize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Standardize all series with the statistics of the fitted collection.

**initial_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Initial segment length of the bottom-up segmentation.

Examples

```
>>> from mvtsa.datasets import make_signatures
>>> data, writer = make_signatures(n_writers=3, n_per_writer=4, random_state=0)
>>> D = CBDTW(n_segments=8, n_components=2).fit(data).pairwise()
>>> D.shape
(12, 12)

```

## Examples using `mvtsa.warping.CBDTW`

!

[Correlation-based dynamic time warping](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_01_cbdtw_signatures.html)

Correlation-based dynamic time warping

!

[When the information is in the correlation structure](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_02_correlation_sequences.html)

When the information is in the correlation structure

!

[Process-dynamics-aware warping: DPCA-CBDTW](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_03_dynamic_cbdtw.html)

Process-dynamics-aware warping: DPCA-CBDTW

!

[Real data: Japanese vowels and Riemannian local distances](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_04_japanese_vowels.html)

Real data: Japanese vowels and Riemannian local distances

!

[A multivariate mixed segment distance](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_06_mixed_segments.html)

A multivariate mixed segment distance

!

[Clustering multivariate recordings: BasicMotions](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_03_basic_motions.html)

Clustering multivariate recordings: BasicMotions

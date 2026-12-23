> Distance matrix of a collection (or between two collections). pairwise method (e.g. a fitted CBDTW). Parallel workers (joblib) for the rows. A family of elastic measures on Cylinder–Bell–Funnel

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html

# mvtsa.pairwise_distances

mvtsa.pairwise_distances(*X*, *Y=None*, *metric='dtw'*, *n_jobs=None*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/distances.html#pairwise_distances)

Distance matrix of a collection (or between two collections).

Parameters:

**X, Y**[`collections`](https://docs.python.org/3/library/collections.html#module-collections)

**metric**`name`, [`callable()`](https://docs.python.org/3/builtins/functions.html#callable)`f(x,y,**kwargs)`, `or``an`[`object`](https://docs.python.org/3/builtins/functions.html#object)`with``a`

`pairwise` method (e.g. a fitted [`CBDTW`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)).

**n_jobs**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Parallel workers (joblib) for the rows.

Examples

```
>>> C = [np.sin(np.linspace(0, 3, 30)), np.sin(np.linspace(0.2, 3.2, 35))]
>>> pairwise_distances(C, metric="dtw").shape
(2, 2)

```

## Examples using `mvtsa.pairwise_distances`

!

[A family of elastic measures on Cylinder–Bell–Funnel](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_02_dtw_variants.html)

A family of elastic measures on Cylinder--Bell--Funnel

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

[Piecewise linear warping: MPLA, SPLA and MDPLA](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_05_pla_mdpla.html)

Piecewise linear warping: MPLA, SPLA and MDPLA

!

[A multivariate mixed segment distance](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_06_mixed_segments.html)

A multivariate mixed segment distance

!

[Hierarchical clustering and distance maps](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_02_hierarchical_maps.html)

Hierarchical clustering and distance maps

!

[Clustering multivariate recordings: BasicMotions](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_03_basic_motions.html)

Clustering multivariate recordings: BasicMotions

!

[Looking inside alignments and collections](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_04_warping_maps.html)

Looking inside alignments and collections

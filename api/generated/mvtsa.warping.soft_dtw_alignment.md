> Soft-DTW value and the expected alignment matrix E=nabla_C,dtw_γ(C): a fuzzy warping path whose entries are the probabilities that two samples are aligned under the Gibbs distribution over all alignments.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.soft_dtw_alignment.html

# mvtsa.warping.soft_dtw_alignment

mvtsa.warping.soft_dtw_alignment(*x*, *y*, *gamma=1.0*, *metric='sqeuclidean'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/elastic.html#soft_dtw_alignment)

Soft-DTW value and the expected alignment matrix $E=\nabla_C\,\mathrm{dtw}_\gamma(C)$: a fuzzy warping path whose entries are the probabilities that two samples are aligned under the Gibbs distribution over all alignments. It visualizes the uncertainty of an alignment ([`mvtsa.viz.plot_alignment_uncertainty()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_alignment_uncertainty.html#mvtsa.viz.plot_alignment_uncertainty)).

## Examples using `mvtsa.warping.soft_dtw_alignment`

!

[Soft-DTW: a differentiable alignment and its uncertainty](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_03_soft_dtw.html)

Soft-DTW: a differentiable alignment and its uncertainty

!

[Looking inside alignments and collections](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_04_warping_maps.html)

Looking inside alignments and collections

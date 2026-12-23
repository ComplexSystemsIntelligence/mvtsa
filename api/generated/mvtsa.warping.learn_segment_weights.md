> Grid search of the weights of a segment-level measure. model is a PLADistance (weights (w_M, w_S)) or a CBDTW whose local is a MixedSegmentDistance. Weights are searched on a simplex grid;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.learn_segment_weights.html

# mvtsa.warping.learn_segment_weights

mvtsa.warping.learn_segment_weights(*model*, *collection*, *labels*, *grid=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/learning.html#learn_segment_weights)

Grid search of the weights of a segment-level measure.

`model` is a [`PLADistance`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.PLADistance.html#mvtsa.warping.PLADistance) (weights `(w_M,w_S)`) or a [`CBDTW`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW) whose `local` is a [`MixedSegmentDistance`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.MixedSegmentDistance.html#mvtsa.warping.MixedSegmentDistance). Weights are searched on a simplex grid; returns `(best_weights,{weights:accuracy})`. The segmentations are computed once.

## Examples using `mvtsa.warping.learn_segment_weights`

!

[Piecewise linear warping: MPLA, SPLA and MDPLA](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_05_pla_mdpla.html)

Piecewise linear warping: MPLA, SPLA and MDPLA

!

[A multivariate mixed segment distance](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_06_mixed_segments.html)

A multivariate mixed segment distance

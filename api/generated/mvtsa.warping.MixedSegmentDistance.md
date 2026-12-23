> Weighted multivariate segment dissimilarity (a generalization of MDPLA). For two segment models the components are "level": mean absolute difference of the means (in units of the collection standard deviation);

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.MixedSegmentDistance.html

# mvtsa.warping.MixedSegmentDistance

classmvtsa.warping.MixedSegmentDistance(*weights=None*, *level_scale=1.0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/segment_dtw.html#MixedSegmentDistance)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Weighted multivariate segment dissimilarity (a generalization of MDPLA).

For two segment models the components are

- `"level"`: mean absolute difference of the means (in units of the collection standard deviation);

- `"trend"`: mean absolute difference of the slope angles, scaled to [0, 1];

- `"structure"`: $1-s_{PCA}$ of the principal subspaces;

- `"scale"`: $\lvert\log(\operatorname{tr}\Sigma_a/\operatorname{tr}\Sigma_b)\rvert$;

- `"duration"`: $\lvert\log(L_a/L_b)\rvert$.

`weights` is a dict of non-negative weights; components with zero weight are skipped. The weights can be learned by `learn_segment_weights()`.

Examples

```
>>> d = MixedSegmentDistance({"level": 1.0, "trend": 1.0})
>>> callable(d)
True

```

## Examples using `mvtsa.warping.MixedSegmentDistance`

!

[A multivariate mixed segment distance](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_06_mixed_segments.html)

A multivariate mixed segment distance

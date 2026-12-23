> Preprocess -> segment -> learn regimes -> label new data. Applied to every (standardized) series. Number of regimes learned by clustering the segment models of the training data; None skips regime learning.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.mlops.AnalysisPipeline.html

# mvtsa.mlops.AnalysisPipeline

classmvtsa.mlops.AnalysisPipeline(*segmenter=None*, *n_regimes=None*, *standardize='zscore'*, *descriptor='gaussian'*, *metric='gaussian_w2'*, *min_regime_length=10*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/pipeline.html#AnalysisPipeline)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Preprocess -> segment -> learn regimes -> label new data.

Parameters:

**segmenter**`segmenter`[`object`](https://docs.python.org/3/builtins/functions.html#object)

Applied to every (standardized) series.

**n_regimes**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Number of regimes learned by clustering the segment models of the training data; `None` skips regime learning.

**standardize**{“zscore”, “robust”, “minmax”, [`None`](https://docs.python.org/3/builtins/constants.html#None)}

**descriptor, metric**`segment``model``and``distance``used``for``the``regimes`

(see [`segment_descriptors()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.segment_descriptors.html#mvtsa.segmentation.segment_descriptors)).

**min_regime_length**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Segments shorter than this are not used to learn the regimes.

Attributes:

**scaler_**`Standardizer`

**regime_models_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of` (`mean`, `covariance`)

Gaussian model of every regime.

**training_segmentations_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``Segmentation`

Examples

```
>>> from mvtsa.datasets import make_regime_process
>>> from mvtsa.segmentation import BottomUp
>>> X, cps, states = make_regime_process(3, 6, 120, random_state=0)
>>> pipe = AnalysisPipeline(BottomUp("normal", n_segments=6, initial_size=12), n_regimes=3).fit(X)
>>> pipe.predict(X).n_segments >= 1
True

```

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/pipeline.html#AnalysisPipeline.predict)

Segment a new series and (if regimes were learned) label its segments.

regime_of(*S*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/pipeline.html#AnalysisPipeline.regime_of)

Regime whose Gaussian model is nearest (2-Wasserstein) to a segment.

score_samples(*X*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/pipeline.html#AnalysisPipeline.score_samples)

Per-sample negative log-likelihood under the best regime model (large values: data unlike any learned regime).

## Examples using `mvtsa.mlops.AnalysisPipeline`

!

[From analysis to a deployable model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_01_pipeline_registry.html)

From analysis to a deployable model

> Dictionary {"class": "module.Class", "params": {...}} of an estimator. From analysis to a deployable model Experiment tracking and model cards

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.mlops.to_config.html

# mvtsa.mlops.to_config

mvtsa.mlops.to_config(*obj*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/config.html#to_config)

Dictionary `{"class":"module.Class","params":{...}}` of an estimator.

Examples

```
>>> from mvtsa.segmentation import PCASegmenter
>>> to_config(PCASegmenter(n_segments=4))["class"]
'mvtsa.segmentation.latent.PCASegmenter'

```

## Examples using `mvtsa.mlops.to_config`

!

[From analysis to a deployable model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_01_pipeline_registry.html)

From analysis to a deployable model

!

[Experiment tracking and model cards](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_03_tracking_cards.html)

Experiment tracking and model cards

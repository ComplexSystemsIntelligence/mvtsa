> Experiment tracking with a local backend and optional MLflow mirroring. Directory of the local runs (root/<experiment>/<run_id>/). Mirror to MLflow if it can be imported.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.mlops.ExperimentTracker.html

# mvtsa.mlops.ExperimentTracker

classmvtsa.mlops.ExperimentTracker(*root='mvtsa_runs'*, *experiment='default'*, *use_mlflow='auto'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/registry.html#ExperimentTracker)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Experiment tracking with a local backend and optional MLflow mirroring.

Usage:

```python
tracker = ExperimentTracker("runs", experiment="segmentation")
with tracker.start_run("pca-q") as run:
    run.log_params({"n_segments": 5})
    run.log_metrics({"covering": 0.93})
    run.log_figure(fig, "segmentation.png")

```

Parameters:

**root**`path`

Directory of the local runs (`root/<experiment>/<run_id>/`).

**experiment**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**use_mlflow**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values) or “auto”

Mirror to MLflow if it can be imported.

runs()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/registry.html#ExperimentTracker.runs)

All local runs as a pandas DataFrame (parameters and metrics).

## Examples using `mvtsa.mlops.ExperimentTracker`

!

[Experiment tracking and model cards](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_03_tracking_cards.html)

Experiment tracking and model cards

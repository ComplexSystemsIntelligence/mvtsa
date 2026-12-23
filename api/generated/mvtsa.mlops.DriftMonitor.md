> Batch-wise drift monitoring against reference data. For every new batch it reports the fraction of samples beyond the T^2 and Q control limits of the reference PCA model (expected: alpha);

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.mlops.DriftMonitor.html

# mvtsa.mlops.DriftMonitor

classmvtsa.mlops.DriftMonitor(*n_components=0.9*, *alpha=0.01*, *similarity_threshold=0.8*, *factor=5.0*, *segmenter=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/monitoring.html#DriftMonitor)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Batch-wise drift monitoring against reference data.

For every new batch it reports

- the fraction of samples beyond the $T^2$ and $Q$ control limits of the reference PCA model (expected: `alpha`);

- the Krzanowski similarity of the batch PCA model to the reference model;

- the largest per-variable Kolmogorov–Smirnov statistic and PSI;

- optionally the KS statistic of the segment durations of a segmenter.

An alert is raised when an exceedance rate is more than `factor` times `alpha`, the similarity is below `similarity_threshold`, or a PSI exceeds 0.25.

Parameters:

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [`float`](https://docs.python.org/3/builtins/functions.html#float)

**alpha**[`float`](https://docs.python.org/3/builtins/functions.html#float)

**similarity_threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float)

**factor**[`float`](https://docs.python.org/3/builtins/functions.html#float)

**segmenter**`segmenter`, `optional`

report()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/mlops/monitoring.html#DriftMonitor.report)

History of the batch reports as a pandas DataFrame.

## Examples using `mvtsa.mlops.DriftMonitor`

!

[Monitoring a deployed model for drift](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_02_drift_monitoring.html)

Monitoring a deployed model for drift

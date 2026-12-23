> Systematic comparison of methods on data sets. A factory returns a fresh method object (e.g. a segmenter class with bound parameters: lambda: PCASegmenter(n_segments=4)).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.Benchmark.html

# mvtsa.evaluation.Benchmark

classmvtsa.evaluation.Benchmark(*methods*, *datasets*, *task='segmentation'*, *metrics=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/evaluation/validation.html#Benchmark)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Systematic comparison of methods on data sets.

Parameters:

**methods**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)`name` -> `factory`

A factory returns a fresh method object (e.g. a segmenter class with bound parameters: `lambda:PCASegmenter(n_segments=4)`).

**datasets**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)`name` -> (`data`, `truth`)

For segmentation: `(X,change_points)`; for clustering: `(collection,labels)`.

**task**{“segmentation”, “clustering”}

**metrics**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``callables`, `optional`

`metric(truth,result)->dictorfloat`; defaults: [`evaluate_segmentation()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.evaluate_segmentation.html#mvtsa.evaluation.evaluate_segmentation) or [`clustering_scores()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.clustering_scores.html#mvtsa.evaluation.clustering_scores).

Examples

```
>>> from mvtsa.datasets import make_piecewise_stationary
>>> from mvtsa.segmentation import BottomUp, PELT
>>> data = {"toy": make_piecewise_stationary(3, 100, 2, random_state=0)[:2]}
>>> res = Benchmark({"bu": lambda: BottomUp("l2", n_segments=3), "pelt": lambda: PELT("l2")}, data).run()
>>> sorted(res["method"].unique())
['bu', 'pelt']

```

pivot(*metric='f1'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/evaluation/validation.html#Benchmark.pivot)

Data sets x methods table of one metric (input of the statistical tests).

## Examples using `mvtsa.evaluation.Benchmark`

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

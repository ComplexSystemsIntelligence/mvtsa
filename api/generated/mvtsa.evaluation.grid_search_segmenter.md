> Grid search of segmenter parameters. factory(**params) returns a segmenter. (unsupervised, criterion="stability"). A key of evaluate_segmentation() ("covering", "f1" …) averaged over the data sets, or "stability".

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.grid_search_segmenter.html

# mvtsa.evaluation.grid_search_segmenter

mvtsa.evaluation.grid_search_segmenter(*factory*, *grid*, *data*, *criterion='covering'*, *n_jobs=None*, *stability_runs=10*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/evaluation/validation.html#grid_search_segmenter)

Grid search of segmenter parameters.

Parameters:

**factory**[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

`factory(**params)` returns a segmenter.

**grid**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)`name` -> [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``values`

**data**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of` (`X`, `change_points`) `pairs` (`supervised`), `or``a``single``series`

(unsupervised, `criterion="stability"`).

**criterion**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

A key of [`evaluate_segmentation()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.evaluate_segmentation.html#mvtsa.evaluation.evaluate_segmentation) (`"covering"`, `"f1"`…) averaged over the data sets, or `"stability"`.

Returns:

**best_params**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

**results**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

## Examples using `mvtsa.evaluation.grid_search_segmenter`

!

[Tuning segmenter parameters](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_04_tuning.html)

Tuning segmenter parameters

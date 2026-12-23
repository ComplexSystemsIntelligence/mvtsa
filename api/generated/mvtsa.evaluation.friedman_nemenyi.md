> Friedman test and Nemenyi critical difference. scores is a pandas DataFrame with data sets as rows and methods as columns.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.friedman_nemenyi.html

# mvtsa.evaluation.friedman_nemenyi

mvtsa.evaluation.friedman_nemenyi(*scores*, *higher_is_better=True*, *alpha=0.05*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/evaluation/validation.html#friedman_nemenyi)

Friedman test and Nemenyi critical difference.

`scores` is a pandas DataFrame with data sets as rows and methods as columns. Returns the average ranks, the Friedman statistic and p-value, and the critical difference of the average ranks (Demšar, 2006).

## Examples using `mvtsa.evaluation.friedman_nemenyi`

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

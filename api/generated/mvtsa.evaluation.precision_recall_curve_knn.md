> Precision at recall levels r = 1..r_items (Bankó, 2015, Alg. 3.1). For every query the neighbours are retrieved in order of distance;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.precision_recall_curve_knn.html

# mvtsa.evaluation.precision_recall_curve_knn

mvtsa.evaluation.precision_recall_curve_knn(*D*, *labels*, *r_items=10*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/evaluation/clustering_metrics.html#precision_recall_curve_knn)

Precision at recall levels `r=1..r_items` (Bankó, 2015, Alg. 3.1).

For every query the neighbours are retrieved in order of distance; when the `r`-th item of the query’s class is reached after `k` retrieved items, the precision at recall `r` is `r/k`. The curve is averaged over all queries; classes with fewer than `r_items+1` members limit `r_items`.

## Examples using `mvtsa.evaluation.precision_recall_curve_knn`

!

[Correlation-based dynamic time warping](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_01_cbdtw_signatures.html)

Correlation-based dynamic time warping

!

[When the information is in the correlation structure](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_02_correlation_sequences.html)

When the information is in the correlation structure

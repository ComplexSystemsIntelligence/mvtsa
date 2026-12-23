> The classes of this collection share the same pool of correlation structures and differ only in their order; the means and variances are the same everywhere and the noise is strong.

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_02_correlation_sequences.html

# When the information is in the correlation structure

The classes of this collection share the same pool of correlation structures and differ only in their *order*; the means and variances are the same everywhere and the noise is strong. Sample-level DTW sees mostly noise, while CBDTW compares the latent structures directly.

```Python
import matplotlib.pyplot as plt
import pandas as pd

from mvtsa import [pairwise_distances](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html#mvtsa.pairwise_distances), viz
from mvtsa import warping as wp
from mvtsa.datasets import [make_correlation_sequences](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_correlation_sequences.html#mvtsa.datasets.make_correlation_sequences)
from mvtsa.evaluation import (
    [knn_accuracy](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.knn_accuracy.html#mvtsa.evaluation.knn_accuracy),
    [mean_average_precision](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.mean_average_precision.html#mvtsa.evaluation.mean_average_precision),
    [precision_recall_curve_knn](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.precision_recall_curve_knn.html#mvtsa.evaluation.precision_recall_curve_knn),
)

C, y = [make_correlation_sequences](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_correlation_sequences.html#mvtsa.datasets.make_correlation_sequences)(n_classes=4, n_per_class=10, random_state=0)
[viz.plot_series](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_series.html#mvtsa.viz.plot_series)(C[0][:, :4], names=["x1", "x2", "x3", "x4"])

```

![plot 02 correlation sequences](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_02_correlation_sequences_001.png)

```
<Figure size 700x500 with 4 Axes>

```

## CBDTW against sample-level measures

```Python
measures = {
    "CBDTW": [wp.CBDTW](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)(n_segments=8, n_components=2).fit(C),
    "CBDTW, Grassmann": [wp.CBDTW](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)(
        n_segments=8, n_components=2, local="grassmann"
    ).fit(C),
    "DTW": "dtw",
    "DTW_I": "dtw_i",
}
rows, curves = , {}
for name, m in measures.items():
    D = [pairwise_distances](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html#mvtsa.pairwise_distances)(C, metric=m)
    curves[name] = [precision_recall_curve_knn](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.precision_recall_curve_knn.html#mvtsa.evaluation.precision_recall_curve_knn)(D, y, r_items=9)
    rows.append(
        {
            "measure": name,
            "1-NN": [knn_accuracy](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.knn_accuracy.html#mvtsa.evaluation.knn_accuracy)(D, y),
            "mAP": [mean_average_precision](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.mean_average_precision.html#mvtsa.evaluation.mean_average_precision)(D, y),
        }
    )
print([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).round(3).to_string(index=False))
[viz.plot_precision_recall](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_precision_recall.html#mvtsa.viz.plot_precision_recall)(curves)

```

![plot 02 correlation sequences](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_02_correlation_sequences_002.png)

```
         measure  1-NN   mAP
           CBDTW 1.000 0.999
CBDTW, Grassmann 1.000 0.998
             DTW 0.800 0.681
           DTW_I 0.175 0.310

<Axes: xlabel='recall', ylabel='precision'>

```

## Parameter study: number of segments and of principal components

```Python
for k in (4, 8, 12):
    for q in (1, 2, 3):
        D = [wp.CBDTW](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)(n_segments=k, n_components=q).fit(C).pairwise()
        print(
            f"{k:2d} segments, {q} PCs: mAP {[mean_average_precision](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.mean_average_precision.html#mvtsa.evaluation.mean_average_precision)(D, y):.3f}"
        )
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

```
 4 segments, 1 PCs: mAP 0.758
 4 segments, 2 PCs: mAP 1.000
 4 segments, 3 PCs: mAP 0.969
 8 segments, 1 PCs: mAP 0.851
 8 segments, 2 PCs: mAP 0.999
 8 segments, 3 PCs: mAP 0.978
12 segments, 1 PCs: mAP 0.877
12 segments, 2 PCs: mAP 0.998
12 segments, 3 PCs: mAP 0.970

```

**Total running time of the script:** (0 minutes 7.566 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)

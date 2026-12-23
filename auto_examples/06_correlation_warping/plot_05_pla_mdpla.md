> Bankó and Abonyi (2015) warp piecewise linear approximations. A segment is described by its mean and by the angle of its slope; MPLA compares means, SPLA the slope angles, and the mixed MDPLA measure their weighted sum.

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_05_pla_mdpla.html

# Piecewise linear warping: MPLA, SPLA and MDPLA

Bankó and Abonyi (2015) warp piecewise linear approximations. A segment is described by its mean and by the angle of its slope; MPLA compares means, SPLA the slope angles, and the mixed MDPLA measure their weighted sum. The tightness of warping (ToW) – the average warping path length relative to the segment count – shows that the mixed measure warps less, i.e. its alignments are more natural.

```Python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mvtsa import [pairwise_distances](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html#mvtsa.pairwise_distances)
from mvtsa import warping as wp
from mvtsa.datasets import [load_gunpoint](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.load_gunpoint.html#mvtsa.datasets.load_gunpoint), [make_cbf](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_cbf.html#mvtsa.datasets.make_cbf)
from mvtsa.evaluation import [knn_accuracy](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.knn_accuracy.html#mvtsa.evaluation.knn_accuracy)

datasets = {"CBF": [make_cbf](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_cbf.html#mvtsa.datasets.make_cbf)(n_per_class=15, random_state=0)}
G, g = [load_gunpoint](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.load_gunpoint.html#mvtsa.datasets.load_gunpoint)()
rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
sel = rng.choice(len(G), 60, replace=False)
datasets["GunPoint"] = ([G[i] for i in sel], g[sel])

```

## Accuracy and tightness of warping

```Python
rows = 
for dname, (C, y) in datasets.items():
    for kind in ("mpla", "spla", "mdpla"):
        p = [wp.PLADistance](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.PLADistance.html#mvtsa.warping.PLADistance)(n_segments=12, kind=kind).fit(C)
        tow = [wp.tightness_of_warping](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.tightness_of_warping.html#mvtsa.warping.tightness_of_warping)(
            list(range(len(C))), p.path, max_pairs=200, random_state=0
        )
        rows.append(
            {
                "data": dname,
                "measure": kind.upper(),
                "1-NN": [knn_accuracy](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.knn_accuracy.html#mvtsa.evaluation.knn_accuracy)(p.pairwise(), y),
                "ToW": tow,
            }
        )
    rows.append(
        {
            "data": dname,
            "measure": "DTW",
            "1-NN": [knn_accuracy](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.knn_accuracy.html#mvtsa.evaluation.knn_accuracy)([pairwise_distances](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html#mvtsa.pairwise_distances)(C, metric="dtw"), y),
            "ToW": [np.nan](https://numpy.org/doc/stable/reference/constants.html#numpy.nan),
        }
    )
print([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).round(3).to_string(index=False))

```

```
    data measure  1-NN   ToW
     CBF    MPLA 0.933 1.311
     CBF    SPLA 0.533 1.267
     CBF   MDPLA 0.644 1.240
     CBF     DTW 1.000   NaN
GunPoint    MPLA 0.900 1.148
GunPoint    SPLA 0.917 1.165
GunPoint   MDPLA 0.950 1.113
GunPoint     DTW 0.933   NaN

```

## Learning the weights of MDPLA

```Python
C, y = datasets["CBF"]
best, scores = [wp.learn_segment_weights](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.learn_segment_weights.html#mvtsa.warping.learn_segment_weights)([wp.PLADistance](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.PLADistance.html#mvtsa.warping.PLADistance)(12), C, y)
print(
    "best (w_M, w_S):",
    tuple(round(w, 2) for w in best),
    "accuracy",
    round(scores[best], 3),
)

```

```
best (w_M, w_S): (0.9, 0.1) accuracy 0.933

```

On CBF the level of the segments carries most of the information, on GunPoint the mixed measure is the best of the three and warps the least: the right weighting depends on the data, which is why it is learned.

```Python
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.8, 3))
ax.plot([w[0] for w in scores], list(scores.values()), "o-", color="#285780")
ax.set_xlabel("$w_M$ (weight of the mean; $w_S = 1 - w_M$)")
ax.set_ylabel("LOO 1-NN accuracy")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 05 pla mdpla](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_05_pla_mdpla_001.png)

**Total running time of the script:** (0 minutes 26.002 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)

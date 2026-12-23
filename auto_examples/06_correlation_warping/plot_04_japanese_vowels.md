> Twelve LPC cepstrum coefficients of nine speakers uttering the vowel pair /ae/ (Kudo, Toyama and Shimbo, 1999; UEA archive). The series are short (7 to 29 frames), so a segment carries few samples.

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_04_japanese_vowels.html

# Real data: Japanese vowels and Riemannian local distances

Twelve LPC cepstrum coefficients of nine speakers uttering the vowel pair /ae/ (Kudo, Toyama and Shimbo, 1999; UEA archive). The series are short (7 to 29 frames), so a segment carries few samples. The correlation structure alone (Krzanowski) separates the speakers poorly; local dissimilarities that compare whole Gaussian segment models – mean *and* covariance – work as well as sample-level DTW at a fraction of the cost.

```Python
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mvtsa import [pairwise_distances](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html#mvtsa.pairwise_distances)
from mvtsa import warping as wp
from mvtsa.datasets import [load_japanese_vowels](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.load_japanese_vowels.html#mvtsa.datasets.load_japanese_vowels)
from mvtsa.evaluation import [knn_accuracy](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.knn_accuracy.html#mvtsa.evaluation.knn_accuracy), [mean_average_precision](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.mean_average_precision.html#mvtsa.evaluation.mean_average_precision)

C, y = [load_japanese_vowels](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.load_japanese_vowels.html#mvtsa.datasets.load_japanese_vowels)()
rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
idx = [np.concatenate](https://numpy.org/doc/stable/reference/generated/numpy.concatenate.html#numpy.concatenate)(
    [
        rng.choice([np.flatnonzero](https://numpy.org/doc/stable/reference/generated/numpy.flatnonzero.html#numpy.flatnonzero)(y == k), 20, replace=False)
        for k in [np.unique](https://numpy.org/doc/stable/reference/generated/numpy.unique.html#numpy.unique)(y)
    ]
)
C, y = [C[i] for i in idx], y[idx]
print(len(C), "utterances, lengths", min(map(len, C)), "-", max(map(len, C)))

```

```
180 utterances, lengths 9 - 26

```

## Local dissimilarities of segment models

```Python
rows = 
for name, m in [
    ("DTW", "dtw"),
    ("DTW_I", "dtw_i"),
    ("CBDTW, Krzanowski", [wp.CBDTW](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)(n_segments=1, n_components=2)),
    (
        "CBDTW, log-Euclidean",
        [wp.CBDTW](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)(n_segments=1, n_components=3, local="log_euclidean"),
    ),
    (
        "CBDTW, Jeffreys",
        [wp.CBDTW](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)(n_segments=1, n_components=3, local="jeffreys"),
    ),
    (
        "CBDTW, Gaussian W2",
        [wp.CBDTW](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)(n_segments=1, n_components=3, local="gaussian_w2"),
    ),
    (
        "CBDTW, Gaussian W2, 2 segments",
        [wp.CBDTW](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.CBDTW.html#mvtsa.warping.CBDTW)(
            n_segments=2, n_components=3, local="gaussian_w2", initial_size=6
        ),
    ),
]:
    t0 = [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)()
    D = [pairwise_distances](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.pairwise_distances.html#mvtsa.pairwise_distances)(C, metric=m if isinstance(m, str) else m.fit(C))
    rows.append(
        {
            "measure": name,
            "1-NN": [knn_accuracy](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.knn_accuracy.html#mvtsa.evaluation.knn_accuracy)(D, y),
            "mAP": [mean_average_precision](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.mean_average_precision.html#mvtsa.evaluation.mean_average_precision)(D, y),
            "seconds": [time.perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)() - t0,
        }
    )
print([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows).round(3).to_string(index=False))

```

```
                       measure  1-NN   mAP  seconds
                           DTW 0.939 0.791    0.327
                         DTW_I 0.967 0.793    3.952
             CBDTW, Krzanowski 0.739 0.513    0.277
          CBDTW, log-Euclidean 0.739 0.501    1.455
               CBDTW, Jeffreys 0.756 0.530    1.154
            CBDTW, Gaussian W2 0.967 0.767    1.567
CBDTW, Gaussian W2, 2 segments 0.933 0.697    4.968

```

## Accuracy and cost at a glance

```Python
table = [pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows)
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6, 3.2))
ax.barh(
    table["measure"],
    table["1-NN"],
    color=["#999999"] * 2 + ["#285780"] * (len(table) - 2),
)
ax.invert_yaxis()
ax.set_xlim(0.5, 1.0)
ax.set_xlabel("leave-one-out 1-NN accuracy (9 speakers)")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 04 japanese vowels](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_04_japanese_vowels_001.png)

**Total running time of the script:** (0 minutes 13.758 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)

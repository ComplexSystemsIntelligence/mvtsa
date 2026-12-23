> A PCA model fitted on normal operation describes the correlation of the variables; the Hotelling T^2 statistic measures the variation inside the model, the Q statistic the distance from it.

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/01_basics/plot_03_pca_models.html

# PCA models: T², Q and similarity factors

A PCA model fitted on normal operation describes the correlation of the variables; the Hotelling $T^2$ statistic measures the variation inside the model, the $Q$ statistic the distance from it. When the correlation structure changes, $Q$ exceeds its control limit – the principle behind PCA-based segmentation and monitoring.

```Python
import matplotlib.pyplot as plt
import numpy as np

from mvtsa import viz
from mvtsa.datasets import [make_correlation_switching](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_correlation_switching.html#mvtsa.datasets.make_correlation_switching)
from mvtsa.representation import (
    [PCAModel](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.PCAModel.html#mvtsa.representation.PCAModel),
    [chordal_distance](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.chordal_distance.html#mvtsa.representation.chordal_distance),
    [krzanowski_similarity](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.krzanowski_similarity.html#mvtsa.representation.krzanowski_similarity),
)

X, cps, _ = [make_correlation_switching](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_correlation_switching.html#mvtsa.datasets.make_correlation_switching)(
    n_segments=2, length=300, random_state=3
)

```

## Monitoring statistics of a reference model

```Python
model = [PCAModel](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.PCAModel.html#mvtsa.representation.PCAModel)(n_components=1).fit(X[:300])  # first regime as reference
t2_lim, q_lim = model.control_limits(alpha=0.01)
q = model.q_statistic(X)
print(
    f"Q limit {q_lim:.3f}; exceedance before/after the change: "
    f"{[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(q[:300] > q_lim):.2f} / {[np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(q[300:] > q_lim):.2f}"
)
[viz.plot_pca_statistics](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_pca_statistics.html#mvtsa.viz.plot_pca_statistics)(X, model)

```

![plot 03 pca models](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_03_pca_models_001.png)

```
Q limit 0.088; exceedance before/after the change: 0.01 / 0.86

<Figure size 700x360 with 2 Axes>

```

## Comparing PCA models: Krzanowski similarity

```Python
m1, m2 = [PCAModel](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.PCAModel.html#mvtsa.representation.PCAModel)(1).fit(X[:300]), [PCAModel](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.PCAModel.html#mvtsa.representation.PCAModel)(1).fit(X[300:])
print(
    "s_PCA(regime 1, regime 1 half) =",
    round(m1.similarity([PCAModel](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.PCAModel.html#mvtsa.representation.PCAModel)(1).fit(X[:150])), 3),
)
print("s_PCA(regime 1, regime 2)      =", round(m1.similarity(m2), 3))
print(
    "chordal distance               =",
    round([chordal_distance](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.chordal_distance.html#mvtsa.representation.chordal_distance)(m1.components_, m2.components_), 3),
)

```

```
s_PCA(regime 1, regime 1 half) = 1.0
s_PCA(regime 1, regime 2)      = 0.11
chordal distance               = 0.943

```

## Parameter study: window length and similarity

The similarity of short windows to the reference fluctuates; longer windows estimate the subspace better.

```Python
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6, 3))
for w in (20, 50, 100):
    s = [
        [krzanowski_similarity](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.krzanowski_similarity.html#mvtsa.representation.krzanowski_similarity)(
            m1.components_, [PCAModel](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.PCAModel.html#mvtsa.representation.PCAModel)(1).fit(X[a : a + w]).components_
        )
        for a in range(0, len(X) - w, 5)
    ]
    ax.plot([np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(0, len(X) - w, 5) + w, s, label=f"window {w}")
ax.axvline(300, color="gray", ls=":")
ax.set_xlabel("window end")
ax.set_ylabel("Krzanowski similarity")
ax.legend(frameon=False)
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 03 pca models](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_03_pca_models_002.png)

**Total running time of the script:** (0 minutes 0.203 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)

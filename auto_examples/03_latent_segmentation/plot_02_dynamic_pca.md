> When the segments differ in their dynamics – here a second-order system whose parameters change while the static gain is kept – a static PCA model sees nothing.

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_02_dynamic_pca.html

# Dynamic PCA segmentation

When the segments differ in their *dynamics* – here a second-order system whose parameters change while the static gain is kept – a static PCA model sees nothing. Dynamic PCA (Ku et al., 1995) augments every sample with its lagged values, so that the principal subspace of the lag matrix encodes the input–output dynamics; segmenting with it (Dobos and Abonyi, 2012; Bankó, 2015) recovers the changes. The number of lags can be chosen from the eigenvalues of the covariance of the lag matrix: a lag that completes a dynamic relation makes the smallest eigenvalue drop by orders of magnitude.

```Python
import matplotlib.pyplot as plt
import numpy as np

import mvtsa as mv
from mvtsa import segmentation as sg
from mvtsa.evaluation import [evaluate_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.evaluate_segmentation.html#mvtsa.evaluation.evaluate_segmentation)
from mvtsa.representation import [select_dpca_lag](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.select_dpca_lag.html#mvtsa.representation.select_dpca_lag)

Y, cps, _ = [mv.datasets.make_dynamic_switching](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_dynamic_switching.html#mvtsa.datasets.make_dynamic_switching)(
    order=2, n_segments=3, length=300, random_state=1
)

```

## Static versus dynamic PCA

```Python
static = [sg.PCASegmenter](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.PCASegmenter.html#mvtsa.segmentation.PCASegmenter)(n_segments=3, n_components=1).segment(Y)
dynamic = [sg.DPCASegmenter](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.DPCASegmenter.html#mvtsa.segmentation.DPCASegmenter)(n_segments=3, lags=2, n_components=5).segment(Y)
for name, s in [("PCA", static), ("DPCA", dynamic)]:
    print(
        f"{name:5s}",
        s.change_points,
        [evaluate_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.evaluate_segmentation.html#mvtsa.evaluation.evaluate_segmentation)(cps, s, len(Y), margin=15)["f1"],
    )
[mv.viz.plot_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_segmentation.html#mvtsa.viz.plot_segmentation)(
    Y, dynamic, truth=cps, names=["u", "y"], title="Dynamic PCA, two lags"
)

```

![Dynamic PCA, two lags](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_02_dynamic_pca_001.png)

```
PCA   [360 560] 0.0
DPCA  [300 600] 1.0

<Axes: title={'center': 'Dynamic PCA, two lags'}, xlabel='time'>

```

## Choosing the number of lags

```Python
Y1, _, _ = [mv.datasets.make_dynamic_switching](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_dynamic_switching.html#mvtsa.datasets.make_dynamic_switching)(
    order=1, n_segments=3, length=300, random_state=0
)
print("selected lag, first-order system: ", [select_dpca_lag](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.select_dpca_lag.html#mvtsa.representation.select_dpca_lag)(Y1))
print("selected lag, second-order system:", [select_dpca_lag](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.select_dpca_lag.html#mvtsa.representation.select_dpca_lag)(Y))
print(
    "Ku et al. (1995) count of relations:",
    [select_dpca_lag](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.select_dpca_lag.html#mvtsa.representation.select_dpca_lag)(Y1, method="ku"),
    [select_dpca_lag](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.representation.select_dpca_lag.html#mvtsa.representation.select_dpca_lag)(Y, method="ku"),
)

```

```
selected lag, first-order system:  1
selected lag, second-order system: 2
Ku et al. (1995) count of relations: 1 1

```

## The pH neutralization process

The titration curve makes the process gain change by orders of magnitude, so the local linear dynamics differ between operating ranges.

```Python
P = [mv.datasets.simulate_ph_cstr](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_ph_cstr.html#mvtsa.datasets.simulate_ph_cstr)(T=720, random_state=0)
seg_ph = [sg.DPCASegmenter](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.DPCASegmenter.html#mvtsa.segmentation.DPCASegmenter)(n_segments=6, lags=2, n_components=0.99).segment(P)
print(
    "pH change points:", seg_ph.change_points, "| input steps every 60 samples"
)
[mv.viz.plot_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_segmentation.html#mvtsa.viz.plot_segmentation)(P, seg_ph, names=["base flow", "pH"])

```

![plot 02 dynamic pca](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_02_dynamic_pca_002.png)

```
pH change points: [ 60 120 240 300 660] | input steps every 60 samples

<Axes: xlabel='time'>

```

## Parameter study: lags

```Python
f1 = [
    [evaluate_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.evaluate_segmentation.html#mvtsa.evaluation.evaluate_segmentation)(
        cps,
        [sg.DPCASegmenter](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.DPCASegmenter.html#mvtsa.segmentation.DPCASegmenter)(3, lags=L, n_components=0.99).segment(Y),
        len(Y),
        15,
    )["f1"]
    for L in range(0, 5)
]
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(4.5, 2.8))
ax.bar([np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(5), f1, color="#285780")
ax.set_xlabel("number of lags")
ax.set_ylabel("F1 (margin 15)")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 02 dynamic pca](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_02_dynamic_pca_003.png)

**Total running time of the script:** (0 minutes 0.160 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)

> Which parts of a long operating record are worth using to identify a process model? Dobos, Bankó and Abonyi (2009) answer it with optimal experiment design: the Fisher information matrix of a time window, built from the output…

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_05_fisher_mma.html

# Informative segments for parameter estimation (MMA polymerization)

Which parts of a long operating record are worth using to identify a process model? Dobos, Bankó and Abonyi (2009) answer it with optimal experiment design: the Fisher information matrix of a time window, built from the output sensitivities with respect to the model parameters, tells how much the window says about the parameters. The criterion series is segmented, and the segments are ranked by information. The case study is the isothermal free-radical polymerization of methyl methacrylate in a CSTR (Doyle, Ogunnaike and Pearson, 1995).

```Python
import matplotlib.pyplot as plt
import numpy as np

from mvtsa import segmentation as sg
from mvtsa.datasets import [MMA_PARAMETERS](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.MMA_PARAMETERS.html#mvtsa.datasets.MMA_PARAMETERS), [simulate_mma_cstr](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_mma_cstr.html#mvtsa.datasets.simulate_mma_cstr)

```

## An operating record

Constant operation, a grade change, excitation by random steps, and constant operation again (sampling time 0.05 h).

```Python
rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(0)
FI = [np.r_](https://numpy.org/doc/stable/reference/generated/numpy.r_.html#numpy.r_)[
    [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(100, 0.016783),
    [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(100, 0.025),
    0.02 + 0.006 * [np.repeat](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html#numpy.repeat)(rng.choice([-1, 1], 20), 5),
    [np.full](https://numpy.org/doc/stable/reference/generated/numpy.full.html#numpy.full)(100, 0.016783),
]
y = [simulate_mma_cstr](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_mma_cstr.html#mvtsa.datasets.simulate_mma_cstr)(FI)

```

## Sensitivities and Fisher-information segmentation

```Python
names = ["kp", "kI", "kfm"]
p0 = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[MMA_PARAMETERS](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.MMA_PARAMETERS.html#mvtsa.datasets.MMA_PARAMETERS)[k] for k in names])

def simulate(p):
    return [simulate_mma_cstr](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_mma_cstr.html#mvtsa.datasets.simulate_mma_cstr)(FI, params=dict(zip(names, p, strict=True)))

S = [sg.finite_difference_sensitivities](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.finite_difference_sensitivities.html#mvtsa.segmentation.finite_difference_sensitivities)(
    simulate, p0, rel_step=1e-4
)  # (T, 1, 3), scaled
fs = [sg.FisherSegmenter](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.FisherSegmenter.html#mvtsa.segmentation.FisherSegmenter)(
    n_segments=5, criterion="logD", window=20, initial_size=10
).fit(S)
print(fs.segmentation_.change_points)
print(fs.ranking_[["segment", "start", "stop", "logD", "E"]].round(2))

```

```
[ 90 120 200 320]
   segment  start  stop   logD             E
0        3    200   320  39.27  1.482217e+06
1        1     90   120  38.18  2.106185e+06
2        0      0    90  25.57  2.505726e+10
3        2    120   200   9.52  1.264131e+11
4        4    320   400   9.52  8.854159e+11

```

The excitation period and the transient of the grade change carry the information; the constant operating periods add almost nothing, so they can be left out of the identification data set.

```Python
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(3, 1, figsize=(7, 5.5), sharex=True)
axes[0].step([np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(len(FI)), FI, color="#285780", where="post")
axes[0].set_ylabel("$F_I$ (m³/h)")
axes[1].plot(y / 1000, color="#E69F00")
axes[1].set_ylabel("$M_n$ (kg/mol)")
axes[2].plot(fs.criterion_, color="#009E73")
axes[2].set_ylabel("log det $F$")
axes[2].set_xlabel("sample")
for ax in axes:
    for c in fs.segmentation_.change_points:
        ax.axvline(c, color="gray", ls=":", lw=1)

```

![plot 05 fisher mma](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_05_fisher_mma_001.png)

## Parameter study: the window of the criterion series

A short window localizes the transients sharply but splits the excitation period; a long one blurs the boundaries.

```Python
for w in (10, 20, 40):
    f = [sg.FisherSegmenter](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.FisherSegmenter.html#mvtsa.segmentation.FisherSegmenter)(
        n_segments=5, criterion="logD", window=w, initial_size=10
    ).fit(S)
    best = f.ranking_.iloc[0]
    print(
        f"window {w}: change points {f.segmentation_.change_points}, most informative {int(best.start)}-{int(best.stop)}"
    )
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

```
window 10: change points [100 120 200 260], most informative 200-260
window 20: change points [ 90 120 200 320], most informative 200-320
window 40: change points [ 80 130 180 330], most informative 180-330

```

**Total running time of the script:** (0 minutes 0.318 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)

> Any cost can be combined with any search strategy. Here a piecewise stationary series with changes of the mean, the variance and the correlation is segmented with five costs and five strategies.

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_01_costs_and_search.html

# Costs and search strategies

Any cost can be combined with any search strategy. Here a piecewise stationary series with changes of the mean, the variance and the correlation is segmented with five costs and five strategies.

```Python
import matplotlib.pyplot as plt
import pandas as pd

from mvtsa import segmentation as sg
from mvtsa import viz
from mvtsa.datasets import [make_piecewise_stationary](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_piecewise_stationary.html#mvtsa.datasets.make_piecewise_stationary)
from mvtsa.evaluation import [evaluate_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.evaluate_segmentation.html#mvtsa.evaluation.evaluate_segmentation)

X, cps, _ = [make_piecewise_stationary](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.make_piecewise_stationary.html#mvtsa.datasets.make_piecewise_stationary)(
    n_segments=5,
    length=150,
    n_variables=3,
    change="all",
    vary=0.3,
    random_state=4,
)

```

## Five costs, bottom-up search

```Python
rows = 
for cost in ("l2", "normal", "linear", "kernel", "pca"):
    seg = [sg.BottomUp](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BottomUp.html#mvtsa.segmentation.BottomUp)(cost, n_segments=5, initial_size=10).segment(X)
    rows.append(
        {"cost": cost, **[evaluate_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.evaluate_segmentation.html#mvtsa.evaluation.evaluate_segmentation)(cps, seg, len(X), margin=10)}
    )
print([pd.DataFrame](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)(rows)[["cost", "f1", "covering", "hausdorff"]])

```

```
     cost    f1  covering  hausdorff
0      l2  0.75  0.768717      143.0
1  normal  1.00  0.963732        7.0
2  linear  0.75  0.768717      143.0
3  kernel  1.00  0.973701        3.0
4     pca  1.00  0.973701        3.0

```

The Gaussian and kernel costs see every kind of change; the L2 and linear costs only see the changes of the mean. The PCA cost – whose reconstruction error is computed around the segment mean with the segment’s own principal subspace – reacts to the changes of the correlation structure, and finds every boundary here because each of them changes the correlations as well.

## Five search strategies, Gaussian cost

```Python
searches = {
    "bottom-up": [sg.BottomUp](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BottomUp.html#mvtsa.segmentation.BottomUp)("normal", n_segments=5, initial_size=10),
    "top-down": [sg.TopDown](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.TopDown.html#mvtsa.segmentation.TopDown)("normal", n_segments=5, jump=5),
    "optimal": [sg.OptimalPartition](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.OptimalPartition.html#mvtsa.segmentation.OptimalPartition)("normal", n_segments=5, jump=10),
    "PELT": [sg.PELT](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.PELT.html#mvtsa.segmentation.PELT)("normal", penalty=250, jump=5, min_size=20),
    "window": [sg.WindowDiscrepancy](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.WindowDiscrepancy.html#mvtsa.segmentation.WindowDiscrepancy)("normal", width=40, n_segments=5),
}
for name, s in searches.items():
    seg = s.segment(X)
    print(
        f"{name:10s}",
        seg.change_points,
        round([evaluate_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.evaluation.evaluate_segmentation.html#mvtsa.evaluation.evaluate_segmentation)(cps, seg, len(X), 10)["covering"], 3),
    )
[viz.plot_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_segmentation.html#mvtsa.viz.plot_segmentation)(
    X,
    searches["PELT"].segment(X),
    truth=cps,
    title="PELT with the Gaussian cost",
)

```

![PELT with the Gaussian cost](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_01_costs_and_search_001.png)

```
bottom-up  [180 320 500 610] 0.964
top-down   [179 319 498 604] 0.989
optimal    [184 314 494 604] 0.958
PELT       [180 320 495 605] 0.974
window     [177 318 498 603] 1.0

<Axes: title={'center': 'PELT with the Gaussian cost'}, xlabel='time'>

```

## Parameter study: the PELT penalty

The BIC default (about 60 here) over-segments this series because the variance changes make the Gaussian likelihood very sensitive; the penalty path shows how the number of change points settles as the penalty grows.

```Python
path = [sg.penalty_path](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.penalty_path.html#mvtsa.segmentation.penalty_path)(
    X, "normal", penalties=[10, 20, 40, 80, 160, 250, 320, 640, 1280]
)
print(path)
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(5, 3))
ax.semilogx(list(path), list(path.values()), "o-")
ax.set_xlabel("penalty")
ax.set_ylabel("number of change points")
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 01 costs and search](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_01_costs_and_search_002.png)

```
{10.0: 101, 20.0: 15, 40.0: 7, 80.0: 6, 160.0: 5, 250.0: 5, 320.0: 4, 640.0: 3, 1280.0: 0}

```

**Total running time of the script:** (0 minutes 0.877 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)

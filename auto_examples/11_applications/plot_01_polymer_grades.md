> A polymer plant produces several grades – here three target molecular weights of poly(methyl methacrylate) – and switches between them.

Source: https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_01_polymer_grades.html

# Grade transitions of a polymerization reactor

A polymer plant produces several grades – here three target molecular weights of poly(methyl methacrylate) – and switches between them. The historical record of such a plant is the raw material of three questions studied by Dobos, Bankó and Abonyi: where are the steady grades and the transitions, which grade is the reactor in, and which periods carry information on the kinetic parameters. The isothermal MMA reactor of Doyle, Ogunnaike and Pearson (1995) produces the data.

```Python
import matplotlib.pyplot as plt
import numpy as np

import mvtsa as mv
from mvtsa import segmentation as sg
from mvtsa.datasets import [MMA_PARAMETERS](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.MMA_PARAMETERS.html#mvtsa.datasets.MMA_PARAMETERS), [simulate_mma_cstr](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_mma_cstr.html#mvtsa.datasets.simulate_mma_cstr)
from mvtsa.explain import [transition_graph](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.explain.transition_graph.html#mvtsa.explain.transition_graph)

```

## A campaign of grade changes

Initiator flow profile: three grades, ramped transitions, small random moves of the operators; sampling time 0.05 h.

```Python
rng = [np.random.default_rng](https://numpy.org/doc/stable/reference/random/generator.html#numpy.random.default_rng)(2)
grades = {"A": 0.012, "B": 0.0168, "C": 0.026}
plan = ["A", "B", "C", "B", "A", "C", "A"]
FI = 
for g in plan:
    level = grades[g]
    if FI:
        FI.extend([np.linspace](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html#numpy.linspace)(FI[-1], level, 20))  # ramped transition
    FI.extend(level * (1 + 0.03 * [np.repeat](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html#numpy.repeat)(rng.normal(size=8), 10)))
FI = [np.asarray](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html#numpy.asarray)(FI)
Mn = [simulate_mma_cstr](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_mma_cstr.html#mvtsa.datasets.simulate_mma_cstr)(FI) * (1 + 0.003 * rng.normal(size=len(FI)))
X = [np.column_stack](https://numpy.org/doc/stable/reference/generated/numpy.column_stack.html#numpy.column_stack)([FI * 1000, Mn / 1000])  # L/h and kg/mol

```

## Steady grades and transitions

Segment-and-cluster: a penalized bottom-up segmentation followed by the clustering of the Gaussian segment models into three states.

```Python
seg = [sg.StateSegmenter](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.StateSegmenter.html#mvtsa.segmentation.StateSegmenter)(
    segmenter=[sg.BottomUp](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BottomUp.html#mvtsa.segmentation.BottomUp)("normal", penalty=40, initial_size=10), n_states=3
).segment(X)
print("segments:", seg.n_segments, "| grade sequence:", seg.labels.tolist())
G = [transition_graph](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.explain.transition_graph.html#mvtsa.explain.transition_graph)(seg, sampling_period=0.05)
print(
    {v: round(G.nodes[v]["total_duration"], 1) for v in G.nodes},
    "hours per state",
)

```

```
segments: 9 | grade sequence: [1, 2, 0, 2, 1, 2, 0, 2, 1]
{1: 13.5, 2: 11.5, 0: 9.0} hours per state

```

The plan was A, B, C, B, A, C, A. The two direct transitions between A and C pass through the molecular weight of grade B, and are labelled B: the state sequence reads A, B, C, B, A, (B), C, (B), A.

```Python
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(
    2, 1, figsize=(7, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
)
[mv.viz.plot_segmentation](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_segmentation.html#mvtsa.viz.plot_segmentation)(
    X, seg, names=["$F_I$ (L/h)", "$M_n$ (kg/mol)"], ax=axes[0]
)
[mv.viz.plot_states](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.viz.plot_states.html#mvtsa.viz.plot_states)(seg, ax=axes[1])

```

![plot 01 polymer grades](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_01_polymer_grades_001.png)

```
<Axes: xlabel='time'>

```

## Which periods identify the kinetics?

```Python
names = ["kp", "kI"]
p0 = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[MMA_PARAMETERS](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.MMA_PARAMETERS.html#mvtsa.datasets.MMA_PARAMETERS)[k] for k in names])
S = [sg.finite_difference_sensitivities](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.finite_difference_sensitivities.html#mvtsa.segmentation.finite_difference_sensitivities)(
    lambda p: [simulate_mma_cstr](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.datasets.simulate_mma_cstr.html#mvtsa.datasets.simulate_mma_cstr)(FI, params=dict(zip(names, p, strict=True))),
    p0,
    rel_step=1e-4,
)
fs = [sg.FisherSegmenter](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.FisherSegmenter.html#mvtsa.segmentation.FisherSegmenter)(
    n_segments=seg.n_segments, criterion="logD", window=20, initial_size=10
).fit(S)
print(
    fs.ranking_[["start", "stop", "logD"]]
    .head(5)
    .round(2)
    .to_string(index=False)
)

```

```
start  stop  logD
  580   610 32.96
  480   510 32.80
  280   480 32.39
  180   210 31.42
    0   110 31.31

```

The transitions are the informative periods; long steady operation adds little, in line with the segmentation-based experiment design of Dobos et al. (2009).

```Python
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(7, 2.4))
ax.plot(fs.criterion_, color="#009E73")
ax.set_ylabel("log det $F$ (window 20)")
ax.set_xlabel("sample")
for c in seg.change_points:
    ax.axvline(c, color="gray", ls=":", lw=0.8)
[plt.show](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.show.html#matplotlib.pyplot.show)()

```

![plot 01 polymer grades](https://complexsystemsintelligence.github.io/mvtsa/_images/sphx_glr_plot_01_polymer_grades_002.png)

**Total running time of the script:** (0 minutes 0.657 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)

> Contribution of the variables to every change. "mean": lvertbar x_right-bar x_leftrvert/s per variable; "variance": lvertlog(s_right^2/s_left^2)rvert; "correlation": the row norms of the difference of the correlation matrices;

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.explain.boundary_contributions.html

# mvtsa.explain.boundary_contributions

mvtsa.explain.boundary_contributions(*X*, *segmentation*, *kind='mean'*, *names=None*, *window=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/explain.html#boundary_contributions)

Contribution of the variables to every change.

Parameters:

**kind**{“mean”, “variance”, “correlation”, “all”}

`"mean"`: $\lvert\bar x_{right}-\bar x_{left}\rvert/s$ per variable; `"variance"`: $\lvert\log(s_{right}^2/s_{left}^2)\rvert$; `"correlation"`: the row norms of the difference of the correlation matrices; `"all"`: the three normalized to unit sum and added.

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Compare only `window` samples on each side of the boundary (default: the whole adjacent segments).

Returns:

[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

One row per change point, one column per variable (rows sum to 1).

## Examples using `mvtsa.explain.boundary_contributions`

!

[A one-page segmentation report](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_01_dashboard.html)

A one-page segmentation report

!

[Explaining operating regimes](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_03_regime_explanation.html)

Explaining operating regimes

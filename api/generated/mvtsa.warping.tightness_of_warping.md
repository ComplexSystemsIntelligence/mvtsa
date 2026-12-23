> Tightness of warping (ToW) of a data set under one local dissimilarity. path_fn(a, b) -> path returning the (L, 2) warping path of two items (e.g. lambda a, b: dtw_path(a, b).path or CBDTW(...).path);

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.tightness_of_warping.html

# mvtsa.warping.tightness_of_warping

mvtsa.warping.tightness_of_warping(*collection*, *path_fn*, *pairs='all'*, *max_pairs=None*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/diagnostics.html#tightness_of_warping)

Tightness of warping (ToW) of a data set under one local dissimilarity.

Parameters:

**collection**`collection``of``series`, `or``of``anything``path_fn``accepts`

**path_fn**[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

`path_fn(a,b)->path` returning the `(L,2)` warping path of two items (e.g. `lambdaa,b:dtw_path(a,b).path` or `CBDTW(...).path`); the path refers to the elements compared (samples or segments).

**pairs**“all” or [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of` (`i`, `j`)

**max_pairs**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Random subset of the pairs.

## Examples using `mvtsa.warping.tightness_of_warping`

!

[Piecewise linear warping: MPLA, SPLA and MDPLA](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_05_pla_mdpla.html)

Piecewise linear warping: MPLA, SPLA and MDPLA

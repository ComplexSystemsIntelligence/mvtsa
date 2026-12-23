> DTW distance of two (multivariate) series. if x is already the cost matrix. Local constraint ("symmetric1" is type I of Rabiner and Juang). Additive cost of every non-diagonal step.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.dtw.html

# mvtsa.warping.dtw

mvtsa.warping.dtw(*x*, *y*, *window=None*, *metric='sqeuclidean'*, *step='symmetric1'*, *penalty=0.0*, *normalize=False*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/dtw.html#dtw)

DTW distance of two (multivariate) series.

Parameters:

**x, y**`arrays` (`T_x`, `n`), (`T_y`, `n`)

**window**`see`[`window_mask()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.window_mask.html#mvtsa.warping.window_mask)

**metric**`local``cost` (`see`[`local_cost_matrix()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.local_cost_matrix.html#mvtsa.warping.local_cost_matrix)), `or``"precomputed"`

if `x` is already the cost matrix.

**step**{“symmetric1”, “symmetric2”, “asymmetric”}

Local constraint (`"symmetric1"` is type I of Rabiner and Juang).

**penalty**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Additive cost of every non-diagonal step.

**normalize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Divide by `T_x+T_y` (symmetric2) or by the path length.

Examples

```
>>> x = np.array([0., 0, 1, 2, 1, 0]); y = np.array([0., 1, 2, 1, 0, 0])
>>> float(dtw(x, y))
0.0

```

## Examples using `mvtsa.warping.dtw`

!

[Dynamic time warping and global constraints](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_01_dtw_basics.html)

Dynamic time warping and global constraints

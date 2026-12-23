> Statistics of one warping path (L, 2). Returns length, tightness (L / max(n, m)), warping_amount (fraction of non-diagonal steps), max_horizontal and max_vertical (longest runs of steps along one axis, i.e.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.path_statistics.html

# mvtsa.warping.path_statistics

mvtsa.warping.path_statistics(*path*, *n=None*, *m=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/diagnostics.html#path_statistics)

Statistics of one warping path `(L,2)`.

Returns `length`, `tightness` (`L/max(n,m)`), `warping_amount` (fraction of non-diagonal steps), `max_horizontal` and `max_vertical` (longest runs of steps along one axis, i.e. the largest singularity), `area` (mean absolute deviation of the path from the diagonal of the `nxm` grid, in fractions of the length) and `pathology` = longest singularity divided by the shorter length.

## Examples using `mvtsa.warping.path_statistics`

!

[Diagnosing and tuning warping](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_04_diagnostics_learning.html)

Diagnosing and tuning warping

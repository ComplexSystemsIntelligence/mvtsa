> Admissible cells of the warping path. window may be None (no constraint), an int or float r (Sakoe–Chiba band of half-width r samples, or r times the length if r < 1), ("sakoe_chiba", r), ("itakura", s) with maximal slope s…

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.window_mask.html

# mvtsa.warping.window_mask

mvtsa.warping.window_mask(*n*, *m*, *window=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/dtw.html#window_mask)

Admissible cells of the warping path.

`window` may be `None` (no constraint), an int or float `r` (Sakoe–Chiba band of half-width `r` samples, or `r` times the length if `r<1`), `("sakoe_chiba",r)`, `("itakura",s)` with maximal slope `s` (Itakura parallelogram), or a boolean array. The band follows the diagonal of the rectangular `nxm` grid.

## Examples using `mvtsa.warping.window_mask`

!

[Dynamic time warping and global constraints](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/05_warping/plot_01_dtw_basics.html)

Dynamic time warping and global constraints

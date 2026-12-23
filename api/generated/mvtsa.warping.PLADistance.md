> Dissimilarities of piecewise linear approximations: MPLA, SPLA and the mixed MDPLA measure (Bankó and Abonyi, 2015). Every series is approximated by n_segments linear segments (bottom-up PLA).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.PLADistance.html

# mvtsa.warping.PLADistance

classmvtsa.warping.PLADistance(*n_segments=10*, *kind='mdpla'*, *weights=(0.5,0.5)*, *warping=True*, *window=None*, *znormalize=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/segment_dtw.html#PLADistance)

Bases: `_SegmentedCollection`

Dissimilarities of piecewise linear approximations: MPLA, SPLA and the mixed MDPLA measure (Bankó and Abonyi, 2015).

Every series is approximated by `n_segments` linear segments (bottom-up PLA). The mean of a segment is scaled to [-1, 1] by the largest absolute segment mean of the collection, and its trend is the angle of its slope, $\arctan(s)$ scaled by $2/\pi$;

- `kind="mpla"`: $d=\lvert\bar x_i-\bar y_j\rvert$;

- `kind="spla"`: $d=\lvert\arctan s_i-\arctan s_j\rvert$ (eq. 5.2);

- `kind="mdpla"`: $d=w_M d_{MPLA}+w_S d_{SPLA}$ (eq. 5.3).

Parameters:

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**kind**{“mpla”, “spla”, “mdpla”}

**weights**(`w_M`, `w_S`)

**warping**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

DTW over segments (`True`) or index-wise comparison.

**window**`DTW``window``over``segment` indices.

**znormalize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

z-normalize every series first (as in the UCR experiments).

## Examples using `mvtsa.warping.PLADistance`

!

[Piecewise linear warping: MPLA, SPLA and MDPLA](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/06_correlation_warping/plot_05_pla_mdpla.html)

Piecewise linear warping: MPLA, SPLA and MDPLA

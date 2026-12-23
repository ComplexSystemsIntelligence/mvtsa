> Regime extraction with the corrected arc curve (FLUSS). Number of regimes to extract. Exclusion zone (in widths) around chosen minima and at the edges.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.FLUSSSegmenter.html

# mvtsa.segmentation.FLUSSSegmenter

classmvtsa.segmentation.FLUSSSegmenter(*width='auto'*, *n_segments=2*, *exclusion_factor=5*, *normalize=True*, *center=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/profiles.html#FLUSSSegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Regime extraction with the corrected arc curve (FLUSS).

Parameters:

**width**[`int`](https://docs.python.org/3/builtins/functions.html#int) or “auto”

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of regimes to extract.

**exclusion_factor**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Exclusion zone (in widths) around chosen minima and at the edges.

**normalize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

z-normalized (default) or plain Euclidean matrix profile.

**center**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Move the change points and `cac_` by half a width (see [`ClaSPSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.ClaSPSegmenter.html#mvtsa.segmentation.ClaSPSegmenter)).

Attributes:

**cac_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

Corrected arc curve (low values = likely regime change).

## Examples using `mvtsa.segmentation.FLUSSSegmenter`

!

[Shape changes: ClaSP and FLUSS](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_03_clasp_fluss.html)

Shape changes: ClaSP and FLUSS

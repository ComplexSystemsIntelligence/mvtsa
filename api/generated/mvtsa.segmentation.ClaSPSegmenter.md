> Recursive segmentation by classification score profiles. Subsequence width ("auto": first autocorrelation peak). Maximal number of segments; otherwise splitting stops when no split reaches threshold.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.ClaSPSegmenter.html

# mvtsa.segmentation.ClaSPSegmenter

classmvtsa.segmentation.ClaSPSegmenter(*width='auto'*, *n_segments=None*, *k=3*, *threshold=0.75*, *min_size=None*, *normalize=True*, *center=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/profiles.html#ClaSPSegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Recursive segmentation by classification score profiles.

Parameters:

**width**[`int`](https://docs.python.org/3/builtins/functions.html#int) or “auto”

Subsequence width (`"auto"`: first autocorrelation peak).

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Maximal number of segments; otherwise splitting stops when no split reaches `threshold`.

**k**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Neighbours of the kNN classifier.

**threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Minimal classification score of an accepted split.

**min_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Minimal segment length (default `5*width`).

**normalize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

z-normalize the subsequences (shape-based, as in ClaSP); `False` also separates segments that differ only in level or amplitude.

**center**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

The profile scores splits between *subsequences*; with `center` the reported change point (and `profile_`) is moved by half a width, to the centre of the subsequences adjacent to the split, which removes a systematic bias of `width/2` samples.

Attributes:

**profile_**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (T,)

Classification score profile of the whole series (first level).

**width_**[`int`](https://docs.python.org/3/builtins/functions.html#int)

## Examples using `mvtsa.segmentation.ClaSPSegmenter`

!

[Shape changes: ClaSP and FLUSS](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_03_clasp_fluss.html)

Shape changes: ClaSP and FLUSS

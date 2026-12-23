> Grow each segment from its start until its cost exceeds max_error (Keogh et al., 2001); suitable for streaming data. Bound of the cost of a segment. Compare the mean cost per sample with max_error.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.SlidingWindow.html

# mvtsa.segmentation.SlidingWindow

classmvtsa.segmentation.SlidingWindow(*cost='linear'*, *max_error=1.0*, *normalize=False*, *min_size=None*, *cost_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#SlidingWindow)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Grow each segment from its start until its cost exceeds `max_error` (Keogh et al., 2001); suitable for streaming data.

Parameters:

**cost**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str) or `cost`[`object`](https://docs.python.org/3/builtins/functions.html#object)

**max_error**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Bound of the cost of a segment.

**normalize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

Compare the *mean* cost per sample with `max_error`.

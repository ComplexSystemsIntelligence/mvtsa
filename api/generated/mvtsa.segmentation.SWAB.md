> Sliding Window And Bottom-up (Keogh et al., 2001): bottom-up segmentation inside a moving buffer, emitting the leftmost segment. As in SlidingWindow; max_error bounds every segment.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.SWAB.html

# mvtsa.segmentation.SWAB

classmvtsa.segmentation.SWAB(*cost='linear'*, *max_error=1.0*, *buffer_size=100*, *min_size=None*, *cost_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#SWAB)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Sliding Window And Bottom-up (Keogh et al., 2001): bottom-up segmentation inside a moving buffer, emitting the leftmost segment.

Parameters:

**cost, max_error, cost_params**

As in [`SlidingWindow`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.SlidingWindow.html#mvtsa.segmentation.SlidingWindow); `max_error` bounds every segment.

**buffer_size**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of samples in the buffer (about five to six segments).

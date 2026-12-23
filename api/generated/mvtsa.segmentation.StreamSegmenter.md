> Windowed application of a batch segmenter to a stream. Re-segment after every step new samples. Change points closer than guard samples to the buffer end are postponed (they may move once more data arrive);

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.StreamSegmenter.html

# mvtsa.segmentation.StreamSegmenter

classmvtsa.segmentation.StreamSegmenter(*segmenter*, *window=500*, *step=50*, *guard=20*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/online.html#StreamSegmenter)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Windowed application of a batch segmenter to a stream.

Parameters:

**segmenter**`segmenter`[`object`](https://docs.python.org/3/builtins/functions.html#object)

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Buffer length.

**step**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Re-segment after every `step` new samples.

**guard**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Change points closer than `guard` samples to the buffer end are postponed (they may move once more data arrive); change points within `guard` of an already reported one are ignored.

partial_fit(*x*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/online.html#StreamSegmenter.partial_fit)

Add samples (one row or a block); returns newly reported change points.

## Examples using `mvtsa.segmentation.StreamSegmenter`

!

[Segmentation of a data stream](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_06_streaming.html)

Segmentation of a data stream

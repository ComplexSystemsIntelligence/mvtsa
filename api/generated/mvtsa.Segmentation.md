> A segmentation of one series. Sorted start indices of the 2nd, 3rd, … segment (0 < t < T). Length T of the segmented series. State (regime) label of each segment; segments with the same label belong to the same state.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.Segmentation.html

# mvtsa.Segmentation

classmvtsa.Segmentation(*change_points*, *n_samples*, *labels=None*, *memberships=None*, *scores=None*, *cost=None*, *meta=<factory>*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#Segmentation)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A segmentation of one series.

Parameters:

**change_points**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int)

Sorted start indices of the 2nd, 3rd, … segment (`0<t<T`).

**n_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Length `T` of the segmented series.

**labels**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

State (regime) label of each segment; segments with the same label belong to the same state.

**memberships**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`T`, `c`), `optional`

Fuzzy memberships of the samples in the segments (fuzzy segmentation).

**scores**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `optional`

Method-specific score of each change point (e.g. merge cost, change probability, classification score).

**cost**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Total cost of the segmentation (cost-based methods).

**meta**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

Method name, parameters and other diagnostics.

Examples

```
>>> s = Segmentation([3, 7], 10)
>>> s.segments
[(0, 3), (3, 7), (7, 10)]
>>> s.to_labels().tolist()
[0, 0, 0, 1, 1, 1, 1, 2, 2, 2]

```

propertybounds

`[0,t_1,...,t_{c-1},T]`.

classmethodfrom_labels(*labels*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#Segmentation.from_labels)

Build a segmentation from a per-sample label sequence.

Every run of equal labels becomes a segment; the run labels become the state labels.

```
>>> Segmentation.from_labels([0, 0, 1, 1, 0]).labels.tolist()
[0, 1, 0]

```

propertysegments

List of half-open `(start,stop)` index ranges.

shift(*offset*, *n_samples=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#Segmentation.shift)

Change points moved by `offset` (used when a method works on a lagged or trimmed copy of the series).

to_frame(*X=None*, *names=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#Segmentation.to_frame)

One row per segment: start, stop, length, state and (if `X` is given) the mean of every variable.

to_labels(*states=False*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#Segmentation.to_labels)

Label of every sample: its segment index, or its state if `states`.

to_ruptures()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#Segmentation.to_ruptures)

Breakpoints in the `ruptures` convention (the end `T` included).

with_labels(*labels*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/_base.html#Segmentation.with_labels)

Copy with state labels attached.

## Examples using `mvtsa.Segmentation`

!

[Clustering segments: recurring patterns across series](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_04_segment_clustering.html)

Clustering segments: recurring patterns across series

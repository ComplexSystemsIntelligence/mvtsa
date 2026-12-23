> Hierarchy of segmentations produced by bottom-up merging. Change points of the initial (finest) segmentation. Change point removed by every merge step, in merge order.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.MergeTree.html

# mvtsa.segmentation.MergeTree

classmvtsa.segmentation.MergeTree(*initial*, *removed*, *criterion*, *total_cost*, *n_samples*, *meta=<factory>*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#MergeTree)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Hierarchy of segmentations produced by bottom-up merging.

Attributes:

**initial**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int)

Change points of the initial (finest) segmentation.

**removed**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int)

Change point removed by every merge step, in merge order.

**criterion**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float)

Merge criterion (cost increase) of every step.

**total_cost**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float)

`total_cost[k]` is the total cost after `k` merges (`total_cost[0]` is the cost of the initial segmentation).

**n_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int)

cost_curve()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#MergeTree.cost_curve)

Total cost as a function of the number of segments.

cut(*n_segments*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#MergeTree.cut)

Change points of the level with `n_segments` segments.

levels(*max_segments=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#MergeTree.levels)

Change points of every level from 1 to `max_segments` segments.

persistence(*normalize=True*, *scale='cost'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#MergeTree.persistence)

Lifetime of every initial change point in the merge hierarchy.

With `scale="cost"` (default) a boundary is born at level 0 and dies at the merge cost at which it is removed – the running maximum of the merge criterion, so that the levels form a filtration as in topological persistence. With `scale="rank"` the lifetime is the number of merges it survives. Boundaries that survive to the coarsest level get the maximum value; `normalize` divides by that maximum. Large values mark stable, important change points.

rank()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#MergeTree.rank)

Importance rank of every initial change point: the number of segments of the coarsest level that still contains it (2 for the most important boundary, which is the last one removed).

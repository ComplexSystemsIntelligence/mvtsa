> Bottom-up merging of adjacent segments by a pairwise dissimilarity. dissimilarity(X, (a, b), (b, c)) -> float: how different the adjacent segments X[a:b] and X[b:c] are (0 = identical).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.NeighborMergeSegmenter.html

# mvtsa.segmentation.NeighborMergeSegmenter

classmvtsa.segmentation.NeighborMergeSegmenter(*dissimilarity*, *n_segments=None*, *threshold=None*, *initial_size=20*, *name='NeighborMerge'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/neighbors.html#NeighborMergeSegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Bottom-up merging of adjacent segments by a pairwise dissimilarity.

Parameters:

**dissimilarity**[`callable()`](https://docs.python.org/3/builtins/functions.html#callable)

`dissimilarity(X,(a,b),(b,c))->float`: how different the adjacent segments `X[a:b]` and `X[b:c]` are (0 = identical).

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Stop at this number of segments.

**threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Stop when the smallest dissimilarity exceeds `threshold`.

**initial_size**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Length of the initial segments.

**name**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Name stored in the result.

Attributes:

**tree_**[`MergeTree`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.MergeTree.html#mvtsa.segmentation.MergeTree)

Merge hierarchy; `criterion` holds the dissimilarity of each merge and `total_cost` its running sum.

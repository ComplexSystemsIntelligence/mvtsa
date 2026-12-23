> Choose the number of segments of a cost-based segmentation. "knee": elbow of the cost curve; "rr": the largest c whose relative reduction still exceeds rr_threshold; "bic": minimal Tlog(cost/T)+k,clog T (Gaussian errors);

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.select_n_segments.html

# mvtsa.segmentation.select_n_segments

mvtsa.segmentation.select_n_segments(*X*, *cost='l2'*, *method='knee'*, *max_segments=20*, *rr_threshold=0.05*, *initial_size=None*, *cost_params=None*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/selection.html#select_n_segments)

Choose the number of segments of a cost-based segmentation.

Parameters:

**method**{“knee”, “rr”, “bic”, “permutation”, “persistence”}

`"knee"`: elbow of the cost curve; `"rr"`: the largest `c` whose relative reduction still exceeds `rr_threshold`; `"bic"`: minimal $T\log(cost/T)+k\,c\log T$ (Gaussian errors); `"permutation"`: [`permutation_test_segments()`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.permutation_test_segments.html#mvtsa.segmentation.permutation_test_segments); `"persistence"`: the largest gap of the logarithmic persistence (merge-cost lifetime) of the change points of the merge hierarchy.

Returns:

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**info**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

Cost curve, relative reductions and method-specific values.

## Examples using `mvtsa.segmentation.select_n_segments`

!

[How many segments?](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_03_number_of_segments.html)

How many segments?

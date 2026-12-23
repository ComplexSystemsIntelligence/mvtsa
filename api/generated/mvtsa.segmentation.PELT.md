> Pruned Exact Linear Time search (Killick et al., 2012): minimizes Σ_i cost(S_i)+β,(c-1) exactly, pruning candidates that can never be optimal. Penalty β per change point.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.PELT.html

# mvtsa.segmentation.PELT

classmvtsa.segmentation.PELT(*cost='l2'*, *penalty='bic'*, *min_size=None*, *jump=1*, *cost_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#PELT)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Pruned Exact Linear Time search (Killick et al., 2012): minimizes $\sum_i cost(S_i)+\beta\,(c-1)$ exactly, pruning candidates that can never be optimal.

Parameters:

**penalty**[`float`](https://docs.python.org/3/builtins/functions.html#float) or “bic”

Penalty $\beta$ per change point.

## Examples using `mvtsa.segmentation.PELT`

!

[Costs and search strategies](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_01_costs_and_search.html)

Costs and search strategies

!

[Consensus of segmentations](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_05_consensus.html)

Consensus of segmentations

!

[Segmentation of a data stream](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_06_streaming.html)

Segmentation of a data stream

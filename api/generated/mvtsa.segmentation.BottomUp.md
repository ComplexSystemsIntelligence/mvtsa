> Bottom-up segmentation by greedy merging of adjacent segments. The series is first cut into segments of initial_size samples; the pair of neighbours whose merging increases the total cost least is merged repeatedly.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BottomUp.html

# mvtsa.segmentation.BottomUp

classmvtsa.segmentation.BottomUp(*cost='l2'*, *n_segments=None*, *penalty=None*, *max_cost=None*, *min_size=None*, *initial_size=None*, *merge_criterion='increase'*, *cost_params=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#BottomUp)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

Bottom-up segmentation by greedy merging of adjacent segments.

The series is first cut into segments of `initial_size` samples; the pair of neighbours whose merging increases the total cost least is merged repeatedly. A heap with lazy invalidation makes a run $O(T/s\,\log(T/s))$ cost evaluations.

Parameters:

**cost**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str) or `cost`[`object`](https://docs.python.org/3/builtins/functions.html#object)

Cost function (see `mvtsa.segmentation.costs`).

**n_segments**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Stop at this number of segments.

**penalty**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Stop when the smallest cost increase exceeds `penalty`.

**max_cost**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Stop when the total cost would exceed `max_cost`.

**min_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Minimal segment length (default: the cost’s own minimum).

**initial_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Length of the initial segments (default `min_size`).

**merge_criterion**{“increase”, “merged”}

`"increase"`: $cost(S_l\cup S_r)-cost(S_l)-cost(S_r)$; `"merged"`: $cost(S_l\cup S_r)$ as in Algorithm 2.1 of Bankó (2015).

**cost_params**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `optional`

Keyword arguments for a cost given by name.

Attributes:

**tree_**[`MergeTree`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.MergeTree.html#mvtsa.segmentation.MergeTree)

The complete merge hierarchy (run until one segment remains when no stopping rule is given).

full_tree(*X*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#BottomUp.full_tree)

Run the merging down to one segment and return the hierarchy.

## Examples using `mvtsa.segmentation.BottomUp`

!

[Costs and search strategies](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_01_costs_and_search.html)

Costs and search strategies

!

[The merge hierarchy: segmentogram and persistence](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/02_cost_segmentation/plot_02_segmentogram.html)

The merge hierarchy: segmentogram and persistence

!

[Operating ranges of an energy indicator](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/03_latent_segmentation/plot_06_energy_regression.html)

Operating ranges of an energy indicator

!

[Consensus of segmentations](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_05_consensus.html)

Consensus of segmentations

!

[Clustering segments: recurring patterns across series](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/07_clustering/plot_04_segment_clustering.html)

Clustering segments: recurring patterns across series

!

[Is the segmentation stable?](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_02_stability.html)

Is the segmentation stable?

!

[Benchmarking segmenters with statistical tests](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/08_evaluation/plot_03_benchmark.html)

Benchmarking segmenters with statistical tests

!

[A one-page segmentation report](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/09_visualization/plot_01_dashboard.html)

A one-page segmentation report

!

[From analysis to a deployable model](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/10_mlops/plot_01_pipeline_registry.html)

From analysis to a deployable model

!

[Grade transitions of a polymerization reactor](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/11_applications/plot_01_polymer_grades.html)

Grade transitions of a polymerization reactor

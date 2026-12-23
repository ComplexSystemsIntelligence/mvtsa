> TICC-style state detection with sparse Gaussian window models. Every sample t is represented by the stacked window [x_t-w+1,…,x_t];

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.SparseGaussianStateSegmenter.html

# mvtsa.segmentation.SparseGaussianStateSegmenter

classmvtsa.segmentation.SparseGaussianStateSegmenter(*n_states=3*, *window=3*, *alpha=0.05*, *beta=50.0*, *max_iter=10*, *random_state=0*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/states.html#SparseGaussianStateSegmenter)

Bases: [`BaseSegmenter`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseSegmenter.html#mvtsa.segmentation.BaseSegmenter)

TICC-style state detection with sparse Gaussian window models.

Every sample `t` is represented by the stacked window $[x_{t-w+1},\dots,x_t]$; every state is a Gaussian whose precision matrix is estimated by the graphical lasso (Friedman, Hastie and Tibshirani, 2008), which exposes the conditional dependencies of the variables across the window. States are assigned by dynamic programming with a penalty `beta` for every switch (Hallac et al., 2017), and the models are re-estimated until the assignment is stable.

Parameters:

**n_states**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**alpha**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Graphical-lasso sparsity.

**beta**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Switching penalty (larger = longer segments).

**max_iter**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

## Examples using `mvtsa.segmentation.SparseGaussianStateSegmenter`

!

[Recurring operating states](https://complexsystemsintelligence.github.io/mvtsa/auto_examples/04_modern_segmentation/plot_02_states.html)

Recurring operating states

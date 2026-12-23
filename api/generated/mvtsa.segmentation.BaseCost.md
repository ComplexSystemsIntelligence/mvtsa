> Interface: fit(X) then error(a, b) for the samples X[a:b]. Smallest segment for which the cost is meaningful. Number of free parameters of one segment model (for BIC/MDL penalties).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseCost.html

# mvtsa.segmentation.BaseCost

classmvtsa.segmentation.BaseCost[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#BaseCost)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Interface: `fit(X)` then `error(a,b)` for the samples `X[a:b]`.

Attributes:

**min_size**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Smallest segment for which the cost is meaningful.

n_params()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#BaseCost.n_params)

Number of free parameters of one segment model (for BIC/MDL penalties).

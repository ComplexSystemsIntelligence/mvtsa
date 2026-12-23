> Residual sum of squares of a straight line fitted to every variable against time (piecewise linear approximation, PLA; Keogh and Pazzani, 1998). O(n) per query.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.CostLinear.html

# mvtsa.segmentation.CostLinear

classmvtsa.segmentation.CostLinear[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#CostLinear)

Bases: [`BaseCost`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseCost.html#mvtsa.segmentation.BaseCost)

Residual sum of squares of a straight line fitted to every variable against time (piecewise linear approximation, PLA; Keogh and Pazzani, 1998). $O(n)$ per query.

n_params()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#CostLinear.n_params)

Number of free parameters of one segment model (for BIC/MDL penalties).

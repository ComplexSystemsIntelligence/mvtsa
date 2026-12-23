> Residual sum of squares of autoregressive models of the given order fitted to every variable inside the segment (detects changes of the dynamics of univariate signals).

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.CostAR.html

# mvtsa.segmentation.CostAR

classmvtsa.segmentation.CostAR(*order=2*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#CostAR)

Bases: [`BaseCost`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseCost.html#mvtsa.segmentation.BaseCost)

Residual sum of squares of autoregressive models of the given `order` fitted to every variable inside the segment (detects changes of the dynamics of univariate signals).

n_params()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#CostAR.n_params)

Number of free parameters of one segment model (for BIC/MDL penalties).

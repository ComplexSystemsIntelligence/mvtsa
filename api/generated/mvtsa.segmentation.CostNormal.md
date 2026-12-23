> Gaussian negative log-likelihood with segment-wise mean and full covariance, (b-a)logdethatΣ_ab (up to constants). Detects changes of the mean, of the variances and of the correlations.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.CostNormal.html

# mvtsa.segmentation.CostNormal

classmvtsa.segmentation.CostNormal(*ridge=0.001*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#CostNormal)

Bases: [`BaseCost`](https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.BaseCost.html#mvtsa.segmentation.BaseCost)

Gaussian negative log-likelihood with segment-wise mean and full covariance, $(b-a)\log\det\hat\Sigma_{ab}$ (up to constants). Detects changes of the mean, of the variances and of the correlations.

Parameters:

**ridge**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Relative diagonal regularization of the covariance estimates.

n_params()[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/costs.html#CostNormal.n_params)

Number of free parameters of one segment model (for BIC/MDL penalties).

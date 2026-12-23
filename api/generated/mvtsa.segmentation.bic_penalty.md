> BIC-type penalty for PELT: n_params * log(T) * sigma2. sigma2 is a robust noise variance (median absolute deviation of first differences) for least-squares costs and 1 for likelihood costs.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.segmentation.bic_penalty.html

# mvtsa.segmentation.bic_penalty

mvtsa.segmentation.bic_penalty(*cost*, *X=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/segmentation/search.html#bic_penalty)

BIC-type penalty for PELT: `n_params*log(T)*sigma2`.

`sigma2` is a robust noise variance (median absolute deviation of first differences) for least-squares costs and 1 for likelihood costs.

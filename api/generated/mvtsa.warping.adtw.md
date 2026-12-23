> Amerced DTW: every non-diagonal (warping) step costs an additional penalty (Herrmann and Webb, 2023). penalty=0 is DTW, a very large penalty approaches the lock-step (Euclidean) distance.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.adtw.html

# mvtsa.warping.adtw

mvtsa.warping.adtw(*x*, *y*, *penalty=1.0*, *metric='sqeuclidean'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/dtw.html#adtw)

Amerced DTW: every non-diagonal (warping) step costs an additional `penalty` (Herrmann and Webb, 2023). `penalty=0` is DTW, a very large penalty approaches the lock-step (Euclidean) distance.

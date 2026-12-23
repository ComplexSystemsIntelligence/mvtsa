> Weighted DTW: the local cost of cell (i, j) is multiplied by w_max/(1+exp(-g(|i-j|-m_c))), where m_c is half of the length; large phase differences are penalized smoothly.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.wdtw.html

# mvtsa.warping.wdtw

mvtsa.warping.wdtw(*x*, *y*, *g=0.05*, *w_max=1.0*, *metric='sqeuclidean'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/dtw.html#wdtw)

Weighted DTW: the local cost of cell `(i,j)` is multiplied by $w_{max}/(1+\exp(-g(|i-j|-m_c)))$, where $m_c$ is half of the length; large phase differences are penalized smoothly.

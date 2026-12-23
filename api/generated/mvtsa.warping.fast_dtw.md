> FastDTW (Salvador and Chan, 2007): project the path found at a coarser resolution, expand it by radius cells and refine. Returns (distance, path); an approximation of DTW in linear time.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.fast_dtw.html

# mvtsa.warping.fast_dtw

mvtsa.warping.fast_dtw(*x*, *y*, *radius=1*, *metric='sqeuclidean'*, *min_size=None*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/dtw.html#fast_dtw)

FastDTW (Salvador and Chan, 2007): project the path found at a coarser resolution, expand it by `radius` cells and refine. Returns `(distance,path)`; an approximation of DTW in linear time.

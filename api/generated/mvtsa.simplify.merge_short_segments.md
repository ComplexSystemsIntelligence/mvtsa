> Remove change points so that every segment has at least min_length samples. A short segment is merged with the neighbour for which the merged segment is cheaper under cost (if X is given), otherwise with its shorter neighbour.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.simplify.merge_short_segments.html

# mvtsa.simplify.merge_short_segments

mvtsa.simplify.merge_short_segments(*segmentation*, *min_length*, *X=None*, *cost='l2'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/simplify.html#merge_short_segments)

Remove change points so that every segment has at least `min_length` samples. A short segment is merged with the neighbour for which the merged segment is cheaper under `cost` (if `X` is given), otherwise with its shorter neighbour.

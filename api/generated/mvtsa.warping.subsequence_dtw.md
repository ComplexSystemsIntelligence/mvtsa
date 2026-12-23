> Best warped match of query inside a longer series. Returns (distance, start, stop, distance_profile): the match covers series[start:stop]; distance_profile[j] is the cost of the best match ending at j.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.subsequence_dtw.html

# mvtsa.warping.subsequence_dtw

mvtsa.warping.subsequence_dtw(*query*, *series*, *metric='sqeuclidean'*, *step='symmetric1'*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/dtw.html#subsequence_dtw)

Best warped match of `query` inside a longer `series`.

Returns `(distance,start,stop,distance_profile)`: the match covers `series[start:stop]`; `distance_profile[j]` is the cost of the best match ending at `j`.

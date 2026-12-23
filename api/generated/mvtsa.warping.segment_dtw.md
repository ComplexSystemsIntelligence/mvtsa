> DTW over two sequences of segment models. With warping=False corresponding segments are compared index by index (requires equal numbers of segments): the SEGPCA-type rigid comparison.

Source: https://complexsystemsintelligence.github.io/mvtsa/api/generated/mvtsa.warping.segment_dtw.html

# mvtsa.warping.segment_dtw

mvtsa.warping.segment_dtw(*A*, *B*, *local='krzanowski'*, *window=None*, *step='symmetric1'*, *weights=(0.5,0.5)*, *scale=None*, *return_path=False*, *warping=True*)[[source]](https://complexsystemsintelligence.github.io/mvtsa/_modules/mvtsa/warping/segment_dtw.html#segment_dtw)

DTW over two sequences of segment models.

With `warping=False` corresponding segments are compared index by index (requires equal numbers of segments): the SEGPCA-type rigid comparison.
